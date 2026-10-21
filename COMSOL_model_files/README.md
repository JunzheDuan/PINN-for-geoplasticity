# COMSOL reference models

This directory contains the COMSOL Multiphysics 6.3 models used to generate the exported reference fields in `../COMSOL_results/`.

The model files are indexed according to the manuscript as `Case1` through `Case11`. Their exported field data use the matching names `case1.txt` through `case11.txt` in `../COMSOL_results/`.

| Paper case | COMSOL model |
|---:|---|
| 1 | `Case1_DP_model.mph` |
| 2 | `Case2_MC_model.mph` |
| 3 | `Case3_HB_model.mph` |
| 4 | `Case4_DP_model_softening.mph` |
| 5 | `Case5_DP_model_softening_finer.mph` |
| 6 | `Case6_DP_model_softening_Coarser.mph` |
| 7 | `Case7_DP_model_unload.mph` |
| 8 | `Case8_DP_model_Bauschinger_ref.mph` |
| 9 | `Case9_DP_model_Bauschinger.mph` |
| 10 | `Case10_DP_model_different_geometry.mph` |
| 11 | `Case11_DP_model_different_geometry2.mph` |

## Hoek--Brown external material

`Case3_HB_model.mph` uses `hb_external_material.dll` through COMSOL's External Material interface. The external-material implementation was written by Junzhe Duan for this project and is distributed under the repository's BSD 3-Clause License.

The supplied DLL targets Windows x86-64 (64-bit). It is not digitally signed. COMSOL Multiphysics is proprietary software and is not included in this repository.

The DLL source code is not distributed in this public repository. Consequently, the binary can be used with the supplied COMSOL model, but it cannot be rebuilt solely from the contents of this repository. Researchers may contact the author regarding source-code access as described in `BUILD.md`.
