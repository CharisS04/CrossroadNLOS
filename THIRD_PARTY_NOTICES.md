# Third party sources

| Source | Included content | License and scope |
| --- | --- | --- |
| [Project Chrono](https://github.com/projectchrono/chrono) | Scene integration based on Chrono APIs; external-project CMake pattern | Original BSD license retained in `LICENSE`; file notices preserved |
| [DENALI](https://github.com/NikhilBehari/denali) | `denali-main/benchmark/main_table` Python source subset, including model, metrics and data utilities | MIT license retained in `denali-main/LICENSE` |
| [Mitsuba 3](https://github.com/mitsuba-renderer/mitsuba3) | External rendering dependency | Not vendored; see upstream license |
| [mitransient](https://github.com/diegoroyo/mitransient) | External transient-rendering dependency | Not vendored; see upstream license |

The directory `chrono-main` is a **scene source subset**, not a complete Chrono distribution. Install Chrono separately. Similarly, `denali-main` contains benchmark source dependencies, not the DENALI dataset or a complete upstream clone.

Copied files came from the author's local workspace. Exact upstream revision and the extent of local modifications have not yet been reconstructed. No claim of a clean upstream snapshot is made. Model architecture and general-purpose framework code are credited to their upstream authors.

The repository's existing BSD license is retained. It does not replace separate third-party licenses. Additional project-wide licensing or authorship claims have not been introduced.
