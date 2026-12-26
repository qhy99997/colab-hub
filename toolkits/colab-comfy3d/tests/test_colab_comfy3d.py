"""
Comprehensive offline unit tests for colab-comfy3d (zero GPU required).

Run:
    uv run python -m unittest discover -s toolkits/colab-comfy3d/tests -v
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parent.parent
COLAB_DIR = ROOT_DIR / "colab"
CLIENT_DIR = ROOT_DIR / "client"
WORKFLOWS_DIR = ROOT_DIR / "workflows"

for p in (COLAB_DIR, CLIENT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bootstrap_comfy3d as boot  # noqa: E402
import colab_job_runner as runner  # noqa: E402
import comfy3d_client as client  # noqa: E402
import workflow_composer as wc  # noqa: E402


def _nodes_by_type(wf: dict, class_type: str) -> list[tuple[str, dict]]:
    return [(nid, node) for nid, node in wf.items() if node.get("class_type") == class_type]


class TestWorkflowComposerCombinations(unittest.TestCase):
    def test_all_valid_geom_refine_tex_combinations(self) -> None:
        for geom in wc.VALID_GEOMS:
            for refine in wc.VALID_REFINES:
                for tex in wc.VALID_TEX:
                    if geom == "mesh" and tex == "voxel":
                        with self.assertRaises(ValueError):
                            wc.compose_workflow(wc.JobSpec(geom=geom, refine=refine, tex=tex, mesh="m.glb", image="f.png"))
                        continue

                    extra = {"right": "r.png", "back": "b.png", "left": "l.png"} if geom == "pixal3d_multiview" else {}
                    spec = wc.JobSpec(
                        geom=geom,
                        refine=refine,
                        tex=tex,
                        image="front.png",
                        mesh="base.glb" if geom == "mesh" else None,
                        extra_views=extra,
                        prefix=f"test_{geom}_{refine}_{tex}",
                    )
                    composed = wc.compose_workflow(spec)
                    errs = wc.validate_workflow_graph(composed.workflow)
                    self.assertEqual(errs, [], f"Graph errors for {geom}/{refine}/{tex}: {errs}")
                    self.assertIn("save_glb_final", composed.output_roles)
                    self.assertIn("save_preview_side", composed.output_roles)
                    self.assertIn("save_preview_iso", composed.output_roles)

                    if refine == "1536":
                        self.assertIn("refine1536", composed.required_packs)
                        upsamples = _nodes_by_type(composed.workflow, "Direct3DV3UpsampleStage")
                        self.assertEqual([n["inputs"]["resolution"] for _, n in upsamples], ["1024", "1536"])
                        unets = [n["inputs"]["unet_name"] for _, n in _nodes_by_type(composed.workflow, "UNETLoader")]
                        self.assertIn("direct3d_v3_1.1_1536_int8_convrot.safetensors", unets)

    def test_tier_standard_multiview_preserves_ultratex(self) -> None:
        spec = wc.spec_from_dict({
            "tier": "standard",
            "multiview": True,
            "image": "front.png",
            "extra_views": {"right": "right.png", "back": "back.png", "left": "left.png"},
            "prefix": "mv_hero",
        })
        self.assertEqual(spec.geom, "pixal3d_multiview")
        self.assertEqual(spec.tex, "ultratex")
        self.assertEqual(spec.refine, "none")

        composed = wc.compose_workflow(spec)
        self.assertEqual(wc.validate_workflow_graph(composed.workflow), [])
        self.assertEqual(len(_nodes_by_type(composed.workflow, "Pixal3DMultiViewConditioning")), 1)
        utex_nodes = _nodes_by_type(composed.workflow, "UltraTexConditioning")
        self.assertEqual(len(utex_nodes), 1)
        utex_inputs = utex_nodes[0][1]["inputs"]
        self.assertEqual(utex_inputs["extra_views"], "on")
        for v in ("right", "back", "left"):
            self.assertIn(f"extra_views.{v}", utex_inputs)
            src_id = utex_inputs[f"extra_views.{v}"][0]
            self.assertEqual(composed.workflow[src_id]["class_type"], "ImageCropToMask")
            self.assertEqual(composed.workflow[src_id]["inputs"]["background"], "#ffffff")
        self.assertIn("multiview", composed.required_packs)
        self.assertIn("ultratex", composed.required_packs)

    def test_tier_hero_multiview_preserves_refine_and_ultratex(self) -> None:
        spec = wc.spec_from_dict({
            "tier": "hero",
            "multiview": True,
            "refine": "1536",
            "image": "front.png",
            "extra_views": {"right": "r.png", "back": "b.png", "left": "l.png"},
            "prefix": "mv_hero_1536",
        })
        composed = wc.compose_workflow(spec)
        self.assertEqual(wc.validate_workflow_graph(composed.workflow), [])
        self.assertEqual(len(_nodes_by_type(composed.workflow, "Pixal3DMultiViewConditioning")), 1)
        self.assertEqual(len(_nodes_by_type(composed.workflow, "Direct3DV3Conditioning")), 1)
        self.assertEqual(len(_nodes_by_type(composed.workflow, "UltraTexConditioning")), 1)
        self.assertIn("refine1536", composed.required_packs)

    def test_nonsquare_alpha_bypass_mask_alignment_chain(self) -> None:
        """Verify LoadImage[1] -> InvertMask -> MaskToImage -> ResizeAndPadImage(black) -> ImageToMask(red)."""
        spec = wc.spec_from_dict({
            "geom": "trellis2",
            "refine": "1024",
            "tex": "ultratex",
            "image": "portrait_800x1600_rgba.png",
            "alpha_bypass": True,
            "prefix": "alpha_test",
        })
        composed = wc.compose_workflow(spec)
        wf = composed.workflow
        self.assertEqual(wc.validate_workflow_graph(wf), [])
        # No BiRefNet nodes when alpha_bypass=True
        self.assertEqual(_nodes_by_type(wf, "RemoveBackground"), [])
        self.assertEqual(_nodes_by_type(wf, "LoadBackgroundRemovalModel"), [])

        # Check both UltraTexConditioning and Direct3DV3Conditioning consume the padded mask chain
        utex = _nodes_by_type(wf, "UltraTexConditioning")[0][1]["inputs"]
        d3d = _nodes_by_type(wf, "Direct3DV3Conditioning")[0][1]["inputs"]

        for cond_name, img_link, mask_link in (
            ("UltraTex", utex["reference"], utex["reference_mask"]),
            ("Direct3DV3", d3d["front_image"], d3d["front_mask"]),
        ):
            pad_img = wf[img_link[0]]
            self.assertEqual(pad_img["class_type"], "ResizeAndPadImage", cond_name)
            self.assertEqual(pad_img["inputs"]["padding_color"], "white")
            self.assertEqual(pad_img["inputs"]["target_width"], 1024)
            self.assertEqual(pad_img["inputs"]["target_height"], 1024)

            i2m = wf[mask_link[0]]
            self.assertEqual(i2m["class_type"], "ImageToMask", cond_name)
            self.assertEqual(i2m["inputs"]["channel"], "red")

            pad_mask = wf[i2m["inputs"]["image"][0]]
            self.assertEqual(pad_mask["class_type"], "ResizeAndPadImage", cond_name)
            self.assertEqual(pad_mask["inputs"]["padding_color"], "black")
            self.assertEqual(pad_mask["inputs"]["target_width"], 1024)
            self.assertEqual(pad_mask["inputs"]["target_height"], 1024)

            m2i = wf[pad_mask["inputs"]["image"][0]]
            self.assertEqual(m2i["class_type"], "MaskToImage", cond_name)

            inv = wf[m2i["inputs"]["mask"][0]]
            self.assertEqual(inv["class_type"], "InvertMask", cond_name)

            load_id, slot = inv["inputs"]["mask"]
            self.assertEqual(wf[load_id]["class_type"], "LoadImage")
            self.assertEqual(slot, 1)
            # Same LoadImage feeds the white-padded reference image
            self.assertEqual(pad_img["inputs"]["image"], [load_id, 0])

    def test_highpoly_skip_remesh_decimate_export_maps_and_4k_propagation(self) -> None:
        spec = wc.spec_from_dict({
            "geom": "trellis2",
            "refine": "none",
            "tex": "ultratex",
            "image": "hero.png",
            "remesh_res": 0,
            "faces": 0,
            "keep_highpoly": True,
            "export_maps": True,
            "tex_size": 4096,
            "preview_preset": "character_sheet",
            "prefix": "char_4k",
        })
        composed = wc.compose_workflow(spec)
        wf = composed.workflow
        self.assertEqual(wc.validate_workflow_graph(wf), [])
        self.assertEqual(_nodes_by_type(wf, "RemeshMesh"), [])
        self.assertEqual(_nodes_by_type(wf, "DecimateMesh"), [])

        # 4K resolution propagated to Unwrap, Normal, AO, and both UltraTex BakeTextureFromViews
        self.assertEqual(_nodes_by_type(wf, "UnwrapMesh")[0][1]["inputs"]["resolution"], 4096)
        self.assertEqual(_nodes_by_type(wf, "BakeNormalMapFromMesh")[0][1]["inputs"]["resolution"], 4096)
        self.assertEqual(_nodes_by_type(wf, "BakeAmbientOcclusion")[0][1]["inputs"]["resolution"], 4096)
        bakes = _nodes_by_type(wf, "BakeTextureFromViews")
        self.assertEqual(len(bakes), 2)
        for _, node in bakes:
            self.assertEqual(node["inputs"]["resolution"], 4096)

        # Output roles all present
        for role in (
            "save_glb_final",
            "save_glb_highpoly",
            "save_map_albedo",
            "save_map_normal",
            "save_map_roughness",
            "save_map_metallic",
            "save_map_ao",
            "save_preview_side",
            "save_preview_iso",
            "save_preview_closeup",
        ):
            self.assertIn(role, composed.output_roles)
            nid = composed.output_roles[role]
            self.assertEqual(wf[nid]["_meta"]["title"], role)

        # character_sheet renders previews at 1024x1024
        side_render = wf[composed.node_roles["preview_render_side"]]
        self.assertEqual(side_render["inputs"]["width"], 1024)
        self.assertEqual(side_render["inputs"]["height"], 1024)

    def test_mesh_ultratex_preserves_uv_and_injects_normal_ao(self) -> None:
        spec = wc.spec_from_dict({
            "tier": "skin",
            "mesh": "rigged_body.glb",
            "image": "front.png",
            "normal_map": "existing_normal.png",
            "ao_map": "existing_ao.png",
            "tex_size": 4096,
            "prefix": "skin_preserve",
        })
        composed = wc.compose_workflow(spec)
        wf = composed.workflow
        self.assertEqual(wc.validate_workflow_graph(wf), [])
        self.assertEqual(_nodes_by_type(wf, "UnwrapMesh"), [])
        self.assertEqual(_nodes_by_type(wf, "RemeshMesh"), [])
        self.assertEqual(_nodes_by_type(wf, "DecimateMesh"), [])
        apply_node = wf[composed.node_roles["apply_texture"]]["inputs"]
        self.assertIn("normal_map", apply_node)
        self.assertIn("occlusion", apply_node)
        self.assertEqual(wf[apply_node["normal_map"][0]]["inputs"]["image"], "existing_normal.png")
        self.assertEqual(wf[apply_node["occlusion"][0]]["inputs"]["image"], "existing_ao.png")

    def test_geom_mesh_ultratex_defaults_preserve_topology_and_uv(self) -> None:
        """`--geom mesh --tex ultratex` without --tier skin must skip Remesh/Decimate/Unwrap by default."""
        parser = wc.argparse.ArgumentParser()
        wc.add_composer_arguments(parser, require_prefix=False)
        args = parser.parse_args([
            "--geom", "mesh",
            "--tex", "ultratex",
            "--mesh", "silky_head.glb",
            "--image", "front.png",
            "--prefix", "silky_pbr",
        ])
        spec = wc.spec_from_dict(wc.namespace_to_spec_dict(args))
        self.assertEqual(spec.remesh_res, 0)
        self.assertEqual(spec.faces, 0)
        self.assertEqual(spec.unwrap, "auto")

        composed = wc.compose_workflow(spec)
        wf = composed.workflow
        self.assertEqual(wc.validate_workflow_graph(wf), [])
        self.assertEqual(_nodes_by_type(wf, "RemeshMesh"), [])
        self.assertEqual(_nodes_by_type(wf, "DecimateMesh"), [])
        self.assertEqual(_nodes_by_type(wf, "MeshSmoothNormals"), [])
        self.assertEqual(_nodes_by_type(wf, "UnwrapMesh"), [])
        self.assertEqual(_nodes_by_type(wf, "BakeNormalMapFromMesh"), [])
        self.assertEqual(len(_nodes_by_type(wf, "UltraTexConditioning")), 1)

        # Explicit overrides on --geom mesh --tex ultratex must still activate Remesh/Decimate/Unwrap
        args_explicit = parser.parse_args([
            "--geom", "mesh",
            "--tex", "ultratex",
            "--mesh", "raw_scan.glb",
            "--image", "front.png",
            "--remesh-res", "512",
            "--faces", "25000",
            "--unwrap", "on",
            "--prefix", "explicit_remesh",
        ])
        comp_exp = wc.compose_workflow(wc.spec_from_dict(wc.namespace_to_spec_dict(args_explicit)))
        self.assertEqual(wc.validate_workflow_graph(comp_exp.workflow), [])
        self.assertEqual(len(_nodes_by_type(comp_exp.workflow, "RemeshMesh")), 1)
        self.assertEqual(len(_nodes_by_type(comp_exp.workflow, "DecimateMesh")), 1)
        self.assertEqual(len(_nodes_by_type(comp_exp.workflow, "UnwrapMesh")), 1)

        # --geom mesh --refine 1024 --tex ultratex regenerates geometry, so default remesh/decimate/unwrap stay active
        comp_ref = wc.compose_workflow(wc.spec_from_dict({
            "geom": "mesh",
            "refine": "1024",
            "tex": "ultratex",
            "mesh": "rough.glb",
            "image": "front.png",
            "prefix": "mesh_refined",
        }))
        self.assertEqual(wc.validate_workflow_graph(comp_ref.workflow), [])
        self.assertEqual(len(_nodes_by_type(comp_ref.workflow, "RemeshMesh")), 1)
        self.assertEqual(len(_nodes_by_type(comp_ref.workflow, "DecimateMesh")), 1)
        self.assertEqual(len(_nodes_by_type(comp_ref.workflow, "UnwrapMesh")), 1)

    def test_pixal3d_to_ultratex_left_right_azimuth_remap(self) -> None:
        """Pixal3D uses anatomical left/right while UltraTex uses viewer-orbit right/left; verify remap."""
        spec_mv = wc.spec_from_dict({
            "geom": "pixal3d_multiview",
            "tex": "ultratex",
            "image": "v_front.png",
            "extra_views": {"right": "v_right.png", "back": "v_back.png", "left": "v_left.png"},
            "prefix": "remap_mv",
        })
        comp_mv = wc.compose_workflow(spec_mv)
        wf = comp_mv.workflow
        r = comp_mv.node_roles
        self.assertEqual(wc.validate_workflow_graph(wf), [])

        def _trace_loaded_image(link: list) -> str:
            cur = wf[link[0]]
            while cur["class_type"] != "LoadImage":
                if "images" in cur["inputs"]:
                    cur = wf[cur["inputs"]["images"][0]]
                elif "image" in cur["inputs"]:
                    cur = wf[cur["inputs"]["image"][0]]
                else:
                    raise AssertionError(f"Cannot trace LoadImage from {cur}")
            return cur["inputs"]["image"]

        p3d_in = wf[r["geom_cond"]]["inputs"]
        self.assertEqual(_trace_loaded_image(p3d_in["right"]), "v_right.png")
        self.assertEqual(_trace_loaded_image(p3d_in["left"]), "v_left.png")
        self.assertEqual(_trace_loaded_image(p3d_in["back"]), "v_back.png")

        utex_in = wf[r["ultratex_cond"]]["inputs"]
        # Swapped left <-> right for UltraTex viewer-orbit slots; back stays back
        self.assertEqual(_trace_loaded_image(utex_in["extra_views.left"]), "v_right.png")
        self.assertEqual(_trace_loaded_image(utex_in["extra_views.right"]), "v_left.png")
        self.assertEqual(_trace_loaded_image(utex_in["extra_views.back"]), "v_back.png")

        # For geom='mesh', UltraTex extra_views use viewer-orbit names directly (no swap)
        comp_mesh = wc.compose_workflow(wc.spec_from_dict({
            "geom": "mesh",
            "tex": "ultratex",
            "mesh": "head.glb",
            "image": "v_front.png",
            "extra_views": {"right": "viewer_right.png", "back": "viewer_back.png", "left": "viewer_left.png"},
            "prefix": "remap_mesh",
        }))
        wf_m = comp_mesh.workflow
        utex_m = wf_m[comp_mesh.node_roles["ultratex_cond"]]["inputs"]

        def _trace_loaded_mesh_view(link: list) -> str:
            cur = wf_m[link[0]]
            while cur["class_type"] != "LoadImage":
                cur = wf_m[cur["inputs"]["images"][0]]
            return cur["inputs"]["image"]

        self.assertEqual(_trace_loaded_mesh_view(utex_m["extra_views.right"]), "viewer_right.png")
        self.assertEqual(_trace_loaded_mesh_view(utex_m["extra_views.left"]), "viewer_left.png")
        self.assertEqual(_trace_loaded_mesh_view(utex_m["extra_views.back"]), "viewer_back.png")

    def test_remesh_qef_cli_param_and_remesh_fill_registry_docs(self) -> None:
        parser = wc.argparse.ArgumentParser()
        wc.add_composer_arguments(parser, require_prefix=False)
        args = parser.parse_args([
            "--geom", "trellis2",
            "--tex", "none",
            "--image", "head.png",
            "--remesh-res", "768",
            "--remesh-fill", "1.0",
            "--remesh-qef", "false",
            "--prefix", "organic_head",
        ])
        spec = wc.spec_from_dict(wc.namespace_to_spec_dict(args))
        self.assertFalse(spec.remesh_qef)
        self.assertEqual(spec.remesh_fill, 1.0)
        composed = wc.compose_workflow(spec)
        remesh_in = composed.workflow[composed.node_roles["remesh"]]["inputs"]
        self.assertIs(remesh_in["sign_mode.qef"], False)
        self.assertEqual(remesh_in["sign_mode.fill"], 1.0)
        self.assertIs(composed.effective_params["remesh_qef"], False)

        # Default stays True
        spec_def = wc.spec_from_dict({"geom": "trellis2", "tex": "none", "image": "armor.png"})
        self.assertTrue(spec_def.remesh_qef)
        comp_def = wc.compose_workflow(spec_def)
        self.assertIs(comp_def.workflow[comp_def.node_roles["remesh"]]["inputs"]["sign_mode.qef"], True)

        # PARAM_REGISTRY includes remesh_qef and accurately documents remesh_fill polarity
        reg_by_name = {p["name"]: p for p in wc.get_param_registry("mesh")}
        self.assertIn("remesh_qef", reg_by_name)
        self.assertIs(reg_by_name["remesh_qef"]["default"], True)
        self.assertIn("false", reg_by_name["remesh_qef"]["when_to_tune"].lower())
        fill_hint = reg_by_name["remesh_fill"]["when_to_tune"].lower()
        self.assertIn("smaller", fill_hint)
        self.assertIn("lower", fill_hint)

    def test_quality_tuning_knobs_and_distill_disable(self) -> None:
        spec = wc.spec_from_dict({
            "geom": "pixal3d_multiview",
            "refine": "1536",
            "tex": "ultratex",
            "image": "front.png",
            "extra_views": {"right": "r.png", "back": "b.png", "left": "l.png"},
            "bg_res": 1536,
            "crop_size": 1024,
            "pad_factor": 1.18,
            "grow_mask": 3,
            "mv_fov": 12.5,
            "geom_steps": "14,20,14",
            "geom_cfg": 6.5,
            "geom_shift": 4.0,
            "geom_rescale_cfg": "0.6,0.4",
            "geom_sampler": "heun",
            "geom_scheduler": "sgm_uniform",
            "refine_steps": "14,12,11",
            "refine_cfg": 3.2,
            "refine_sampler": "euler",
            "remesh_res": 768,
            "remesh_band": 0.8,
            "remesh_smooth_iters": 0,
            "remesh_fill": 12.0,
            "remesh_project_back": 0.5,
            "drop_small_components": 0.0,
            "faces": 80000,
            "qem_feature_weight": 4.0,
            "crease_angle": 65.0,
            "uv_segmenter": "xatlas",
            "uv_padding": 6,
            "tex_size": 4096,
            "bake_cage_dist": 0.015,
            "ao_samples": 64,
            "ao_max_dist": 0.25,
            "ao_strength": 0.65,
            "ultratex_orbit_count": 4,
            "ultratex_poles": "top and bottom",
            "ultratex_steps": "12,10",
            "ultratex_distill_strength": 0.0,
            "ultratex_sla_keep": 60.0,
            "ultratex_blend_exp": 2.5,
            "ultratex_fill_unseen": False,
            "ultratex_albedo_lora": 0.95,
            "ultratex_mr_lora": 0.8,
            "prefix": "tuned",
        })
        composed = wc.compose_workflow(spec)
        wf = composed.workflow
        r = composed.node_roles
        self.assertEqual(wc.validate_workflow_graph(wf), [])
        self.assertEqual(wf[r["geom_cond"]]["inputs"]["fov"], 12.5)
        self.assertEqual(wf[r["geom_sampler_struct"]]["inputs"]["steps"], 14)
        self.assertEqual(wf[r["geom_sampler_shape"]]["inputs"]["steps"], 20)
        self.assertEqual(wf[r["geom_sampler_upsample"]]["inputs"]["steps"], 14)
        self.assertEqual(wf[r["geom_sampler_struct"]]["inputs"]["cfg"], 6.5)
        self.assertEqual(wf[r["geom_sampling_sd3"]]["inputs"]["shift"], 4.0)
        self.assertEqual(wf[r["geom_rescale_struct"]]["inputs"]["multiplier"], 0.6)
        self.assertEqual(wf[r["geom_rescale_shape"]]["inputs"]["multiplier"], 0.4)
        self.assertEqual(wf[r["refine_sampler_512"]]["inputs"]["steps"], 14)
        self.assertEqual(wf[r["refine_sampler_1024"]]["inputs"]["steps"], 12)
        self.assertEqual(wf[r["refine_sampler_1536"]]["inputs"]["steps"], 11)
        self.assertEqual(wf[r["refine_cfg_1536"]]["inputs"]["cfg"], 3.2)
        self.assertEqual(wf[r["remesh"]]["inputs"]["resolution"], 768)
        self.assertEqual(wf[r["remesh"]]["inputs"]["smooth_iters"], 0)
        self.assertEqual(wf[r["remesh"]]["inputs"]["project_back"], 0.5)
        self.assertEqual(wf[r["decimate"]]["inputs"]["target_face_count"], 80000)
        self.assertEqual(wf[r["decimate"]]["inputs"]["placement_mode.feature_edge_quadric_weight"], 4.0)
        self.assertEqual(wf[r["smooth_normals"]]["inputs"]["crease_angle"], 65.0)
        self.assertEqual(wf[r["unwrap_mesh"]]["inputs"]["segmenter"], "xatlas")
        self.assertEqual(wf[r["unwrap_mesh"]]["inputs"]["padding"], 6)
        self.assertEqual(wf[r["bake_normal"]]["inputs"]["cage_distance"], 0.015)
        self.assertEqual(wf[r["bake_ao"]]["inputs"]["samples"], 64)
        self.assertEqual(wf[r["bake_ao"]]["inputs"]["max_distance"], 0.25)
        self.assertEqual(wf[r["bake_ao"]]["inputs"]["strength"], 0.65)
        self.assertEqual(wf[r["ultratex_bsa"]]["inputs"]["selection.keep_percent"], 60.0)
        # Distill LoRA completely omitted when ultratex_distill_strength == 0.0
        self.assertNotIn("ultratex_lora_distill", r)
        self.assertEqual(wf[r["ultratex_lora_albedo"]]["inputs"]["model"], [r["ultratex_bsa"], 0])
        self.assertEqual(wf[r["ultratex_lora_albedo"]]["inputs"]["strength_model"], 0.95)
        self.assertEqual(wf[r["ultratex_lora_mr"]]["inputs"]["strength_model"], 0.8)
        # Orbit count 4 + top and bottom => batch_size 6 (ComfyUI UltraTexConditioning canonical requirement)
        self.assertEqual(wf[r["ultratex_orbit"]]["inputs"]["count"], 4)
        self.assertEqual(wf[r["ultratex_latent"]]["inputs"]["batch_size"], 6)
        self.assertEqual(wf[r["ultratex_sampler_albedo"]]["inputs"]["steps"], 12)
        self.assertEqual(wf[r["ultratex_sampler_mr"]]["inputs"]["steps"], 10)
        self.assertEqual(wf[r["ultratex_bake_albedo"]]["inputs"]["blend_exponent"], 2.5)
        self.assertEqual(wf[r["ultratex_bake_albedo"]]["inputs"]["fill_unseen"], False)

    def test_presets_apply_across_all_stages(self) -> None:
        hq = wc.compose_workflow(wc.spec_from_dict({"geom": "trellis2", "refine": "1024", "tex": "ultratex", "preset": "hq", "image": "a.png"}))
        fast = wc.compose_workflow(wc.spec_from_dict({"geom": "trellis2", "refine": "1024", "tex": "ultratex", "preset": "fast", "image": "a.png"}))
        self.assertEqual(hq.workflow[hq.node_roles["geom_sampler_shape"]]["inputs"]["steps"], 18)
        self.assertEqual(fast.workflow[fast.node_roles["geom_sampler_shape"]]["inputs"]["steps"], 10)
        self.assertEqual(hq.workflow[hq.node_roles["refine_sampler_1024"]]["inputs"]["steps"], 12)
        self.assertEqual(fast.workflow[fast.node_roles["refine_sampler_1024"]]["inputs"]["steps"], 8)
        self.assertEqual(hq.workflow[hq.node_roles["ultratex_latent"]]["inputs"]["batch_size"], 6)
        self.assertEqual(fast.workflow[fast.node_roles["ultratex_latent"]]["inputs"]["batch_size"], 4)
        self.assertEqual(hq.workflow[hq.node_roles["remesh"]]["inputs"]["resolution"], 768)
        self.assertEqual(fast.workflow[fast.node_roles["remesh"]]["inputs"]["resolution"], 512)

    def test_calibrated_defaults_and_ablation_guardrails(self) -> None:
        # 1. Calibrated defaults from double-blind L4 ablation
        spec = wc.spec_from_dict({"geom": "pixal3d_multiview", "tex": "ultratex", "image": "f.png"})
        self.assertEqual(spec.mv_fov, 12.0)
        self.assertEqual(spec.ultratex_sla_keep, 40.0)
        self.assertEqual(spec.ultratex_blend_exp, 2.5)
        self.assertEqual(spec.ultratex_distill_strength, 0.5)
        self.assertEqual(spec.ultratex_steps, (4, 6))
        self.assertEqual(spec.remesh_smooth_iters, 1)

        # 2. Guardrail: UltraTex orbit_count != 4 or single pole must raise ValueError
        with self.assertRaises(ValueError):
            wc.spec_from_dict({"geom": "trellis2", "tex": "ultratex", "image": "f.png", "ultratex_orbit_count": 6})
        with self.assertRaises(ValueError):
            wc.spec_from_dict({"geom": "trellis2", "tex": "ultratex", "image": "f.png", "ultratex_poles": "top"})

        # 3. Guardrail: remesh_res=0 + faces>0 on production TRELLIS2/Pixal3D/Direct3D-v3 must raise ValueError
        with self.assertRaises(ValueError):
            wc.spec_from_dict({"geom": "trellis2", "tex": "none", "image": "f.png", "remesh_res": 0, "faces": 30000})
        with self.assertRaises(ValueError):
            wc.spec_from_dict({"geom": "pixal3d_multiview", "tex": "none", "image": "f.png", "remesh_res": 0, "faces": 60000})

        # Allowed: draft (512^3 screening) and remesh_res=0 with faces=0 (raw highpoly export)
        draft_spec = wc.spec_from_dict({"tier": "draft", "image": "f.png"})
        self.assertEqual(draft_spec.remesh_res, 0)
        self.assertEqual(draft_spec.faces, 15000)
        raw_hp = wc.spec_from_dict({"geom": "trellis2", "tex": "none", "image": "f.png", "remesh_res": 0, "faces": 0})
        self.assertEqual(raw_hp.remesh_res, 0)
        self.assertEqual(raw_hp.faces, 0)

    def test_overrides_by_role_and_node_id_and_external_workflow(self) -> None:
        spec = wc.spec_from_dict({
            "tier": "standard",
            "image": "a.png",
            "overrides": [
                "remesh.smooth_iters=0",
                "remesh.sign_mode.fill=35.5",
                "ultratex_bsa.selection.keep_percent=55.0",
            ],
        })
        composed = wc.compose_workflow(spec)
        self.assertEqual(composed.workflow[composed.node_roles["remesh"]]["inputs"]["smooth_iters"], 0)
        self.assertEqual(composed.workflow[composed.node_roles["remesh"]]["inputs"]["sign_mode.fill"], 35.5)
        self.assertEqual(composed.workflow[composed.node_roles["ultratex_bsa"]]["inputs"]["selection.keep_percent"], 55.0)

        # Direct node ID override on an external workflow JSON
        ext = wc.load_external_workflow(
            WORKFLOWS_DIR / "hero_pipeline.json",
            overrides=["42.resolution=768", "save_glb_final.filename_prefix=3d/custom_out"],
            prefix="custom_out",
        )
        self.assertEqual(ext.workflow["42"]["inputs"]["resolution"], 768)
        self.assertEqual(ext.workflow["70"]["inputs"]["filename_prefix"], "3d/custom_out")
        self.assertEqual(ext.output_roles["save_glb_final"], "70")

    def test_params_json_not_shadowed_by_cli_defaults(self) -> None:
        parser = wc.argparse.ArgumentParser()
        wc.add_composer_arguments(parser, require_prefix=False)
        args = parser.parse_args([
            "--image", "a.png",
            "--params-json", json.dumps({"keep_highpoly": True, "faces": 0, "seed": 777, "preview_preset": "character_sheet"}),
        ])
        spec = wc.spec_from_dict(wc.namespace_to_spec_dict(args))
        self.assertTrue(spec.keep_highpoly)
        self.assertEqual(spec.faces, 0)
        self.assertEqual(spec.seed, 777)
        self.assertEqual(spec.preview_preset, "character_sheet")

    def test_param_registry_schema(self) -> None:
        reg = wc.get_param_registry()
        self.assertGreaterEqual(len(reg), 35)
        required_keys = {"name", "stage", "default", "type", "range_or_choices", "when_to_tune", "cost_hint"}
        for entry in reg:
            self.assertTrue(required_keys.issubset(entry.keys()), f"Missing keys in {entry}")
        mesh_params = wc.get_param_registry("mesh")
        self.assertTrue(all(p["stage"] == "mesh" for p in mesh_params))
        self.assertGreater(len(mesh_params), 5)


class TestSplit2x2AndQASheetAndChunking(unittest.TestCase):
    def test_split_2x2_quadrants_and_rgba(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            grid = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
            draw = ImageDraw.Draw(grid)
            draw.rectangle([0, 0, 99, 99], fill=(255, 0, 0, 255))       # TL: front
            draw.rectangle([100, 0, 199, 99], fill=(0, 255, 0, 255))    # TR: right
            draw.rectangle([0, 100, 99, 199], fill=(0, 0, 255, 255))    # BL: back
            draw.rectangle([100, 100, 199, 199], fill=(255, 255, 0, 128))  # BR: left semi-transparent
            src = td_path / "sheet_2x2.png"
            grid.save(src)

            out = wc.split_grid_2x2(src, td_path / "views", prefix="hero", grid_order=("front", "right", "back", "left"))
            self.assertEqual(set(out.keys()), {"front", "right", "back", "left"})
            expected_rgba = {
                "front": (255, 0, 0, 255),
                "right": (0, 255, 0, 255),
                "back": (0, 0, 255, 255),
                "left": (255, 255, 0, 128),
            }
            for view, rgba in expected_rgba.items():
                with Image.open(out[view]) as im:
                    self.assertEqual(im.size, (100, 100))
                    self.assertEqual(im.getpixel((50, 50)), rgba)

    def test_stitch_qa_sheet_object_and_character(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bg = (72, 72, 82)
            sides, isos, closeups = [], [], []
            for idx in range(4):
                im = Image.new("RGB", (1024, 1024), bg)
                d = ImageDraw.Draw(im)
                d.ellipse([440, 120, 584, 280], fill=(220, 180, 160))  # head
                d.rectangle([380, 280, 644, 880], fill=(100 + idx * 30, 110, 140))  # body
                p = td_path / f"side_{idx}.png"
                im.save(p)
                sides.append(p)
            for idx in range(2):
                im = Image.new("RGB", (1024, 1024), bg)
                ImageDraw.Draw(im).rectangle([360, 200, 660, 800], fill=(140, 160, 180))
                p = td_path / f"iso_{idx}.png"
                im.save(p)
                isos.append(p)
            for idx in range(2):
                im = Image.new("RGB", (1024, 1024), bg)
                ImageDraw.Draw(im).ellipse([420, 110, 600, 300], fill=(230, 190, 170))
                p = td_path / f"closeup_{idx}.png"
                im.save(p)
                closeups.append(p)

            obj_out = td_path / "qa_obj.png"
            runner.stitch_qa_sheet(sides, isos, obj_out, preview_preset="object_6view")
            with Image.open(obj_out) as im:
                self.assertEqual(im.size, (1536, 1024))

            char_out = td_path / "qa_char.png"
            runner.stitch_qa_sheet(sides, isos, char_out, preview_preset="character_sheet", closeup_paths=closeups)
            with Image.open(char_out) as im:
                self.assertEqual(im.size, (1536, 1536))

    def test_collect_outputs_by_role_ignores_glb_dict_order(self) -> None:
        history = {
            "outputs": {
                "10": {"3d": [{"filename": "asset_final.glb", "subfolder": "3d"}]},
                "99": {"3d": [{"filename": "asset_highpoly.glb", "subfolder": "3d"}]},
                "20": {"images": [{"filename": "albedo.png", "subfolder": "3d"}]},
                "21": {"images": [{"filename": "normal.png", "subfolder": "3d"}]},
                "30": {"images": [{"filename": "side_01.png", "subfolder": "3d"}]},
                "31": {"images": [{"filename": "iso_01.png", "subfolder": "3d"}]},
                "32": {"images": [{"filename": "closeup_01.png", "subfolder": "3d"}]},
            }
        }
        roles = {
            "save_glb_final": "10",
            "save_glb_highpoly": "99",
            "save_map_albedo": "20",
            "save_map_normal": "21",
            "save_preview_side": "30",
            "save_preview_iso": "31",
            "save_preview_closeup": "32",
        }
        col = runner.collect_outputs_by_role(history, roles, comfy_dir=Path("/fake/ComfyUI"))
        self.assertEqual(col["primary_glb"].name, "asset_final.glb")
        self.assertEqual(col["highpoly_glb"].name, "asset_highpoly.glb")
        self.assertEqual(col["maps"]["albedo"].name, "albedo.png")
        self.assertEqual(col["maps"]["normal"].name, "normal.png")
        self.assertEqual([p.name for p in col["closeup_imgs"]], ["closeup_01.png"])

    def test_chunked_upload_and_reassemble_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src_file = td_path / "huge_highpoly.glb"
            payload = (b"GLTF_TEST_DATA_0123456789" * 500) + b"TAIL"
            src_file.write_bytes(payload)

            remote_store = td_path / "remote"
            remote_store.mkdir()

            def fake_put(_url: str, _token: str, raw: bytes, remote_path: str) -> dict:
                dst = remote_store / Path(remote_path).name
                dst.write_bytes(raw)
                return {"name": dst.name, "path": remote_path, "size": len(raw)}

            with mock.patch.object(client, "colab_ensure_dir"), mock.patch.object(client, "_colab_put_bytes", side_effect=fake_put):
                up_res = client.colab_upload(
                    "https://colab.test",
                    "tok",
                    src_file,
                    "content/ComfyUI/input/huge_highpoly.glb",
                    chunk_threshold=4096,
                    chunk_size=3000,
                )

            self.assertTrue(up_res["chunked"])
            self.assertGreater(len(up_res["parts"]), 3)
            manifest_path = remote_store / "huge_highpoly.glb.chunks.json"
            self.assertTrue(manifest_path.exists())

            reassembled_out = remote_store / "huge_highpoly.glb"
            res = runner.reassemble_chunks(manifest_path, keep_parts=True, out_path=reassembled_out)
            self.assertTrue(res["ok"])
            self.assertEqual(reassembled_out.read_bytes(), payload)

            # Corrupt a chunk and verify SHA-256 integrity rejection
            part0 = remote_store / "huge_highpoly.glb.part000"
            part0.write_bytes(b"X" + part0.read_bytes()[1:])
            with self.assertRaises(RuntimeError):
                runner.reassemble_chunks(manifest_path, keep_parts=False, out_path=remote_store / "bad.glb")

            # Restore and verify cleanup when keep_parts=False
            part0.write_bytes(payload[:3000])
            res2 = runner.reassemble_chunks(manifest_path, keep_parts=False, out_path=reassembled_out)
            self.assertTrue(res2["ok"])
            self.assertFalse(manifest_path.exists())
            self.assertEqual(list(remote_store.glob("*.part*")), [])

    def test_runner_prepare_job_split_2x2_rgba_auto_multiview(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            grid = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
            ImageDraw.Draw(grid).rectangle([10, 10, 50, 50], fill=(200, 100, 80, 255))
            ImageDraw.Draw(grid).rectangle([74, 10, 114, 50], fill=(80, 200, 100, 255))
            ImageDraw.Draw(grid).rectangle([10, 74, 50, 114], fill=(80, 100, 200, 255))
            ImageDraw.Draw(grid).rectangle([74, 74, 114, 114], fill=(200, 200, 80, 255))
            (td_path / "sheet.png").write_bytes(b"")
            grid.save(td_path / "sheet.png")

            with mock.patch.object(runner, "COMFY_INPUT", td_path):
                composed, prefix, preview_preset, use_alpha = runner.prepare_job_workflow({
                    "tier": "standard",
                    "image": "sheet.png",
                    "split_2x2": True,
                    "grid_order": "front,right,back,left",
                    "alpha": "auto",
                    "prefix": "char_mv",
                })
            self.assertEqual(prefix, "char_mv")
            self.assertEqual(preview_preset, "object_6view")
            self.assertTrue(use_alpha)
            self.assertEqual(wc.validate_workflow_graph(composed.workflow), [])
            self.assertEqual(_nodes_by_type(composed.workflow, "RemoveBackground"), [])
            self.assertEqual(len(_nodes_by_type(composed.workflow, "Pixal3DMultiViewConditioning")), 1)
            self.assertEqual(len(_nodes_by_type(composed.workflow, "UltraTexConditioning")), 1)
            self.assertEqual(composed.effective_params["geom"], "pixal3d_multiview")
            self.assertEqual(composed.effective_params["tex"], "ultratex")

    def test_download_manifest_fetches_highpoly_and_maps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_remote_files = {
                "content/ComfyUI/output/3d/hero_manifest.json": json.dumps({
                    "primary_glb_remote": "content/ComfyUI/output/3d/hero.glb",
                    "highpoly_glb_remote": "content/ComfyUI/output/3d/hero_highpoly.glb",
                    "qa_sheet_remote": "content/ComfyUI/output/3d/hero_qa_sheet.png",
                    "maps_remote": {
                        "albedo": "content/ComfyUI/output/3d/hero_map_albedo.png",
                        "normal": "content/ComfyUI/output/3d/hero_map_normal.png",
                    },
                    "effective_params": {"tex_size": 4096},
                    "metrics": {"faces": 50000},
                }).encode("utf-8"),
                "content/ComfyUI/output/3d/hero.glb": b"glb-final",
                "content/ComfyUI/output/3d/hero_highpoly.glb": b"glb-highpoly",
                "content/ComfyUI/output/3d/hero_qa_sheet.png": b"png-qa",
                "content/ComfyUI/output/3d/hero_map_albedo.png": b"png-albedo",
                "content/ComfyUI/output/3d/hero_map_normal.png": b"png-normal",
            }

            def fake_dl(_url: str, _token: str, rpath: str, lpath: Path) -> int:
                lpath.parent.mkdir(parents=True, exist_ok=True)
                data = fake_remote_files[rpath]
                lpath.write_bytes(data)
                return len(data)

            with mock.patch.object(client, "colab_download", side_effect=fake_dl):
                res = client.cmd_download_manifest(
                    "https://colab.test",
                    "tok",
                    "content/ComfyUI/output/3d/hero_manifest.json",
                    td_path / "out",
                )
            self.assertTrue(res["ok"])
            self.assertTrue(Path(res["primary_glb"]).exists())
            self.assertTrue(Path(res["highpoly_glb"]).exists())
            self.assertEqual(set(res["maps"].keys()), {"albedo", "normal"})
            self.assertTrue(Path(res["maps"]["albedo"]).exists())
            self.assertEqual(res["effective_params"]["tex_size"], 4096)

    def test_qa_brief_includes_effective_params_and_criteria_without_lowpoly_hardcoding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m_path = Path(td) / "char_manifest.json"
            m_path.write_text(
                json.dumps({
                    "geom": "pixal3d_multiview",
                    "refine": "1536",
                    "tex": "ultratex",
                    "preset": "hq",
                    "alpha_bypass": True,
                    "metrics": {"faces": 120000, "vertices": 62000, "extents_xyz": [0.7, 1.72, 0.3], "size_mb": 24.5},
                    "effective_params": {"remesh_smooth_iters": 0, "tex_size": 4096, "mv_fov": 12.0},
                }),
                encoding="utf-8",
            )
            brief = client.cmd_qa_brief(
                "concept.png",
                "qa.png",
                slot="character",
                manifest_path=str(m_path),
                criteria="Check East Asian facial anatomy and clean eyelid contour.",
            )
            self.assertIn("East Asian facial anatomy", brief)
            self.assertIn('"tex_size": 4096', brief)
            self.assertIn("remesh_smooth_iters", brief)
            self.assertNotIn("3,000-6,000", brief)


class TestBootstrapAndStaticWorkflowsAndCLIs(unittest.TestCase):
    def test_bootstrap_packs_all_includes_refine1536(self) -> None:
        expanded = boot.expand_pack_names(["all"])
        self.assertIn("refine1536", expanded)
        self.assertEqual(expanded, ["core", "ultratex", "refine", "refine1536", "multiview"])

        with tempfile.TemporaryDirectory() as td:
            status = boot.check_models_status(["all"], comfy_dir=Path(td))
            self.assertFalse(status["all_ready"])
            self.assertIn("refine1536", status["packs"])
            self.assertGreater(status["missing_total"], 10)

    def test_static_workflow_json_templates_clean_and_valid(self) -> None:
        json_files = sorted(WORKFLOWS_DIR.glob("*.json"))
        self.assertEqual(len(json_files), 7)
        for jf in json_files:
            wf = json.loads(jf.read_text(encoding="utf-8"))
            errs = wc.validate_workflow_graph(wf)
            self.assertEqual(errs, [], f"{jf.name} graph errors: {errs}")
            _, output_roles = wc.extract_roles_from_workflow(wf)
            self.assertIn("save_glb_final", output_roles, f"{jf.name} missing save_glb_final")

            # Verify zero 1K AO/Normal or 384 Remesh regressions
            for _, node in _nodes_by_type(wf, "RemeshMesh"):
                self.assertGreaterEqual(node["inputs"]["resolution"], 512, f"{jf.name} RemeshMesh < 512")
            for _, node in _nodes_by_type(wf, "BakeNormalMapFromMesh"):
                self.assertGreaterEqual(node["inputs"]["resolution"], 2048, f"{jf.name} BakeNormalMapFromMesh < 2048")
            for _, node in _nodes_by_type(wf, "BakeAmbientOcclusion"):
                self.assertGreaterEqual(node["inputs"]["resolution"], 2048, f"{jf.name} BakeAmbientOcclusion < 2048")

    def test_cli_entrypoints_params_and_build(self) -> None:
        py = sys.executable
        out_runner = subprocess.check_output([py, str(COLAB_DIR / "colab_job_runner.py"), "params", "--stage", "texture"], text=True)
        parsed_r = json.loads(out_runner)
        self.assertTrue(len(parsed_r["params"]) > 5)

        out_client = subprocess.check_output([py, str(CLIENT_DIR / "comfy3d_client.py"), "params", "--stage", "mesh"], text=True)
        parsed_c = json.loads(out_client)
        self.assertTrue(len(parsed_c["params"]) > 5)

        with tempfile.TemporaryDirectory() as td:
            out_wf = Path(td) / "built.json"
            build_out = subprocess.check_output(
                [
                    py,
                    str(CLIENT_DIR / "comfy3d_client.py"),
                    "build",
                    "--tier", "standard",
                    "--multiview",
                    "--refine", "1536",
                    "--image", "front.png",
                    "--extra-views", '{"right":"r.png","back":"b.png","left":"l.png"}',
                    "--tex-size", "4096",
                    "--faces", "0",
                    "--export-maps",
                    "--override", "remesh.smooth_iters=0",
                    "--out-json", str(out_wf),
                ],
                text=True,
            )
            meta = json.loads(build_out)
            self.assertTrue(meta["ok"])
            self.assertIn("refine1536", meta["required_packs"])
            wf = json.loads(out_wf.read_text(encoding="utf-8"))
            self.assertEqual(wc.validate_workflow_graph(wf), [])
            self.assertEqual(_nodes_by_type(wf, "DecimateMesh"), [])
            self.assertEqual(_nodes_by_type(wf, "RemeshMesh")[0][1]["inputs"]["smooth_iters"], 0)

            # Test bootstrap --check-only CLI
            chk_out = subprocess.check_output(
                [py, str(COLAB_DIR / "bootstrap_comfy3d.py"), "--packs", "all", "--check-only"],
                text=True,
            )
            chk = json.loads(chk_out)
            self.assertIn("refine1536", chk["packs_requested"])
            self.assertIn("comfyui_present", chk)

            # Test comfy3d_client.py split-2x2 CLI
            grid_p = Path(td) / "grid.png"
            Image.new("RGB", (64, 64), (120, 130, 140)).save(grid_p)
            split_out = subprocess.check_output(
                [
                    py,
                    str(CLIENT_DIR / "comfy3d_client.py"),
                    "split-2x2",
                    "--input", str(grid_p),
                    "--out-dir", str(Path(td) / "split_out"),
                    "--prefix", "hero",
                ],
                text=True,
            )
            sp = json.loads(split_out)
            self.assertTrue(sp["ok"])
            self.assertEqual(set(sp["views"].keys()), {"front", "right", "back", "left"})
            for vp in sp["views"].values():
                self.assertTrue(Path(vp).exists())

            # Test comfy3d_client.py build --workflow-json external pass-through
            ext_out = Path(td) / "ext_patched.json"
            ext_meta = json.loads(
                subprocess.check_output(
                    [
                        py,
                        str(CLIENT_DIR / "comfy3d_client.py"),
                        "build",
                        "--workflow-json", str(WORKFLOWS_DIR / "hero_pipeline.json"),
                        "--override", "42.smooth_iters=0",
                        "--out-json", str(ext_out),
                    ],
                    text=True,
                )
            )
            self.assertTrue(ext_meta["ok"])
            ext_wf = json.loads(ext_out.read_text(encoding="utf-8"))
            self.assertEqual(ext_wf["42"]["inputs"]["smooth_iters"], 0)

    def test_decimate_mode_midpoint_and_diagnose_playbook_and_static_defaults(self) -> None:
        # midpoint must emit placement_mode="midpoint" with NO placement_mode.* sub-keys
        spec_mid = wc.spec_from_dict({"geom": "trellis2", "tex": "none", "image": "x.png", "faces": 20000, "decimate_mode": "midpoint"})
        comp_mid = wc.compose_workflow(spec_mid)
        dec_inputs = comp_mid.workflow[comp_mid.node_roles["decimate"]]["inputs"]
        self.assertEqual(dec_inputs["placement_mode"], "midpoint")
        self.assertFalse(any(k.startswith("placement_mode.") for k in dec_inputs))

        # qem retains feature-edge quadric sub-keys
        spec_qem = wc.spec_from_dict({"geom": "trellis2", "tex": "none", "image": "x.png", "faces": 20000, "decimate_mode": "qem"})
        comp_qem = wc.compose_workflow(spec_qem)
        qem_inputs = comp_qem.workflow[comp_qem.node_roles["decimate"]]["inputs"]
        self.assertEqual(qem_inputs["placement_mode"], "qem")
        self.assertIn("placement_mode.feature_edge_quadric_weight", qem_inputs)

        with self.assertRaises(ValueError):
            wc.spec_from_dict({"geom": "trellis2", "tex": "none", "image": "x.png", "decimate_mode": "invalid"})

        # Static workflow JSONs stay aligned with calibrated defaults
        hero = json.loads((WORKFLOWS_DIR / "hero_pipeline.json").read_text(encoding="utf-8"))
        self.assertEqual(hero["43"]["inputs"]["target_face_count"], 45000)
        self.assertEqual(hero["51"]["inputs"]["selection.keep_percent"], 40.0)
        self.assertEqual(hero["64"]["inputs"]["blend_exponent"], 2.5)
        self.assertEqual(hero["67"]["inputs"]["blend_exponent"], 2.5)

        t2u = json.loads((WORKFLOWS_DIR / "trellis2_ultratex.json").read_text(encoding="utf-8"))
        self.assertEqual(t2u["43"]["inputs"]["target_face_count"], 30000)
        self.assertEqual(t2u["51"]["inputs"]["selection.keep_percent"], 40.0)
        self.assertEqual(t2u["64"]["inputs"]["blend_exponent"], 2.5)
        self.assertEqual(t2u["67"]["inputs"]["blend_exponent"], 2.5)

        upbr = json.loads((WORKFLOWS_DIR / "ultratex_pbr.json").read_text(encoding="utf-8"))
        self.assertEqual(upbr["2"]["inputs"]["selection.keep_percent"], 40.0)
        self.assertEqual(upbr["20"]["inputs"]["blend_exponent"], 2.5)
        self.assertEqual(upbr["23"]["inputs"]["blend_exponent"], 2.5)

        mv = json.loads((WORKFLOWS_DIR / "pixal3d_multiview.json").read_text(encoding="utf-8"))
        mv_cond = [n for n in mv.values() if n.get("class_type") == "Pixal3DMultiViewConditioning"][0]
        self.assertEqual(mv_cond["inputs"]["fov"], 12.0)

        # Playbook lookup & CLI diagnose + qa-brief anti-loop content
        hits = wc.get_troubleshooting_playbook(query="帽檐")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["id"], "mv_brow_visor_spur")

        py = sys.executable
        diag_out = json.loads(
            subprocess.check_output(
                [py, str(CLIENT_DIR / "comfy3d_client.py"), "diagnose", "--symptom", "back hole"],
                text=True,
                encoding="utf-8",
            )
        )
        self.assertIn("Anti-loop rule", diag_out["anti_loop_policy"])
        self.assertTrue(any(m["id"] == "thin_back_holes" for m in diag_out["matches"]))

        qa_out = subprocess.check_output(
            [py, str(CLIENT_DIR / "comfy3d_client.py"), "qa-brief", "--concept", "c.png", "--qa-sheet", "q.png", "--slot", "character"],
            text=True,
            encoding="utf-8",
        )
        self.assertIn("Anti-loop rule", qa_out)
        self.assertIn("eyelashes/wispy hairs", qa_out)
        self.assertIn("decimate_mode=midpoint", qa_out)


if __name__ == "__main__":
    unittest.main()
