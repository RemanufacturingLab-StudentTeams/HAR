# Startscripts

Deze map bevat alle launchers voor de pipelines. Elk script bestaat in twee
smaken:

- `run_<naam>.bat` — Windows (dubbelklikken of vanuit `cmd`/PowerShell);
- `run_<naam>.sh` — Linux/macOS (start met `./scripts/run_<naam>.sh`).

De scripts bepalen zelf de projectmap, dus je kunt ze vanuit elke map starten.
`run_common.bat` en `run_common.sh` regelen de gedeelde virtuele omgeving
(`.venv`), de automatische CUDA-build van torch bij een NVIDIA-GPU (vóór de
overige requirements), de pip fast-check op de hash van `requirements.txt` en
de importcontrole. Gebruik `--upgrade` om de hash-check over te slaan en de
packages opnieuw te laten controleren.

## Linux/macOS

```bash
chmod +x scripts/*.sh
./scripts/run_yolo_test.sh
```

Op Debian/Ubuntu zijn meestal deze pakketten nodig:

```bash
sudo apt install python3 python3-venv git ffmpeg
```

De startscripts detecteren een NVIDIA-GPU via `nvidia-smi` en installeren dan
automatisch de CUDA-build van torch (via `src/duplo/cuda_torch_setup.py`, ~2 GB).
De wheelindex volgt de CUDA-versie die de NVIDIA-driver ondersteunt. Op
machines zonder NVIDIA-GPU of met `DUPLO_SKIP_CUDA_TORCH=1` blijft de
standaard torch-build staan. Een andere index kiezen kan met
`DUPLO_TORCH_INDEX_URL`:

```bash
DUPLO_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 ./scripts/run_yolo_test.sh
```

## Scripts

| Script | Doel |
| --- | --- |
| `run_yolo_test` | YOLO26x-detectie (baseline) |
| `run_handpose_test` | MediaPipe-handlandmarks |
| `run_tracking_test` | YOLO + ByteTrack |
| `run_rfdetr_test` | RF-DETR-detectie |
| `run_rfdetr_seg_test` | RF-DETR-segmentatie |
| `run_grounding_dino_test` | Grounding DINO (open-vocabulary) |
| `run_yolo_world_test` | YOLO-World (open-vocabulary) |
| `run_yolo_seg_test` | YOLO26-segmentatie |
| `run_sam3_test` | SAM3-segmentatie |
| `run_sam31_test` | SAM 3.1-segmentatie |
| `run_sam31_tracking_test` | SAM 3.1 + ByteTrack |
| `run_vitra_test` | VITRA zero-shot handactie-voorspelling |
| `run_xclip_test` | X-CLIP-actieclassificatie |
| `run_internvideo2_test` | InternVideo2-actieclassificatie |
| `run_actionclip_test` | ActionCLIP-actieclassificatie |
| `run_smolvlm2_test` | SmolVLM2-actieclassificatie |
| `run_internvideo25_test` | InternVideo2.5-actieclassificatie |
| `run_internvideo3_test` | InternVideo3-actieclassificatie |
| `run_compare_models` | Taakbewust benchmarkrapport |
| `run_benchmark` | Alias voor `run_compare_models` |
| `run_benchmark_compare` | Geselecteerde modellen/video's benchmarken |
| `run_benchmark_suite` | Unittests + benchmarkrapport |
| `run_unit_tests` | Automatische unittests zonder model/GPU |
| `run_asr_test` | Spraakannotatie (eigen `.venv-asr`) |
| `run_asr_excel` | Spraakannotatie naar Excel |
| `run_common` | Gedeelde venv- en pip-setup (wordt gesourced/aangeroepen) |

## Voorbeelden

```bat
rem Windows
scripts\run_yolo_test.bat
scripts\run_yolo_test.bat --device gpu
scripts\run_vitra_test.bat --upgrade
scripts\run_benchmark_compare.bat --preset action --video data\Disassembly1.mp4
```

```bash
# Linux/macOS
./scripts/run_yolo_test.sh
./scripts/run_yolo_test.sh --device gpu
./scripts/run_vitra_test.sh --upgrade
./scripts/run_benchmark_compare.sh --preset action --video data/Disassembly1.mp4
```

De voertaal van de console-output is Nederlands. De Python-pipelines staan in
`src/`; de configuratie in `configs/baseline.yaml`; resultaten komen in
`outputs/` (niet in git).
