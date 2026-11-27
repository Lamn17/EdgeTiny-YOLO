# Configuration files

```
configs/
  edgetiny_yolo.yaml              EdgeTiny-YOLO, the model of the paper
  eval_visdrone_ap.yaml           AP evaluation on VisDrone (conf 0.001, single-label NMS)
  eval_visdrone_ap_hailo_nms.yaml FP32 reference matched to the Hailo NMS (multi-label, 100/class)
  baselines/                      re-implemented baselines (the YOLO baselines come from Ultralytics)
  ablations/                      one component of EdgeTiny-YOLO removed or replaced
  datasets/                       dataset definition, paths through ${DYSOD_DATA_ROOT}
  edge_devices/                   one template per accelerator; point base_640 at the compiled artifact
```

The YOLO11n, YOLO12n and YOLO26n baselines are the stock Ultralytics YAMLs (`yolo11n.yaml` and so
on) and are therefore not copied into this directory; `baselines/` holds only the models that had to
be written for this work.

## Renamed and removed files (18/11/2026)

`docs/arch_precheck.md` is a pre-registration log and was deliberately left unchanged, so it still
names the old paths. This table maps them to the current tree.

| In the paper | Old path | New path |
|---|---|---|
| EdgeTiny-YOLO | `configs/arch/rrdet_rep.yaml` | `configs/edgetiny_yolo.yaml` |
| `+ CCG, R = 8`, `CCG (h, w, r, g)` | `configs/arch/rrdet_ccg.yaml` | `configs/ablations/ccg.yaml` |
| `+ margin-shifted DFL` | `configs/arch/rrdet_ccg_dflm.yaml` | `configs/ablations/ccg_dfl_margin.yaml` |
| `CCG (h, w, g)` | `configs/arch/rrdet_ccg_hwg.yaml` | `configs/ablations/ccg_no_region.yaml` |
| `CCG (g)` | `configs/arch/rrdet_ccg_g.yaml` | `configs/ablations/ccg_global_only.yaml` |
| `Coordinate attention` | `configs/arch/rrdet_ca.yaml` | `configs/ablations/coord_attention.yaml` |
| FBRT-YOLO-N | `configs/arch/fbrt_yolo_n.yaml` | `configs/baselines/fbrt_yolo_n.yaml` |
| — | `configs/dataset.yaml` | `configs/datasets/visdrone.yaml` |
| — | `configs/experiment_eval_ap.yaml` | `configs/eval_visdrone_ap.yaml` |
| — | `configs/experiment_eval_ap_hailo.yaml` | `configs/eval_visdrone_ap_hailo_nms.yaml` |
| — | `configs/devices/hailo.yaml` | `configs/edge_devices/hailo8.yaml` |
| — | `configs/devices/qualcomm.yaml` | `configs/edge_devices/qualcomm_htp.yaml` |
| — | `configs/devices/jetson.yaml` | `configs/edge_devices/jetson_tensorrt.yaml` |
| — | `configs/devices/reference.yaml` | `configs/edge_devices/cpu_onnx_reference.yaml` |

The 21 architecture YAMLs of the exploratory phase (`v1_*`, `v2_*`, `c_*`, `d_*`, `e_*`, `n0`–`n2`,
`dr8_*`, `rrdet2a`, `rrdet2b`, `rrdet3*`, `rrdet_c1_lk`, `rrdet_c2_soep`, `rrdet_c3_lk_soep`,
`rrdet_c2psa`, `rrdet_foldgate`, `rrdet_l10_dcg*`) were deleted on 18/11/2026 by decision of the
owner; no result of the paper uses them. Their blocks are still implemented in
`src/detection/modules.py`, so the YAMLs can be written again from `docs/arch_precheck.md`.
