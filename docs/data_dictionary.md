# Data Dictionary

The dataset is synthetic but astronomy-inspired.

| column | description |
|---|---|
| `star_id` | Unique row identifier. |
| `temperature_k` | Effective surface temperature in Kelvin. |
| `luminosity_solar` | Luminosity relative to the Sun. |
| `radius_solar` | Radius relative to the Sun. |
| `absolute_magnitude` | Intrinsic brightness measure. Lower values indicate brighter stars. |
| `color_index_bv` | Approximate B-V color index. Bluer stars have smaller values. |
| `mass_solar` | Mass relative to the Sun. |
| `metallicity_feh` | Approximate metallicity measure. |
| `spectral_class` | Target label: one of `O`, `B`, `A`, `F`, `G`, `K`, `M`. |

## Notes

The feature relationships are simplified and are used only for ML practice. The dataset is not a substitute for a real astronomical survey.
