# Data management

The proposed source is McGill University's [BrainWeb Simulated Brain
Database](https://brainweb.bic.mni.mcgill.ca/). BrainWeb generates MRI
volumes with a simulator. This project proposes to use simulated images and
anatomical model data only. Clinical patient scans are outside its scope.

Milestone 1 requires no downloads. The foundation checks use small numerical
arrays created in memory.

## Local directories

| Directory | Purpose |
| --- | --- |
| `raw/` | Preserve original downloads unchanged, including any approved tissue labels. |
| `processed/` | Keep derived files separate from originals and traceable to their inputs. |

Keep data files out of Git. Do not force-add ignored files, embed volumes in
notebooks or publish datasets without explicit instructions from the
researcher.

## Future acquisition procedure

Proceed only after the researcher approves the selection and requests acquisition.

1. Review BrainWeb's current access, use and citation guidance. Check any
   applicable redistribution conditions before sharing files.
2. Use the [normal brain volume selector](https://brainweb.bic.mni.mcgill.ca/selection_normal.html)
   for the approved images. If tissue labels are requested, consult the
   [normal brain anatomical model](https://brainweb.bic.mni.mcgill.ca/brainweb/anatomic_normal.html)
   and record which representation was selected.
3. Save the original files under `raw/`. Record the source URL, retrieval date,
   version if supplied, selection settings, format, filenames, byte sizes and
   SHA-256 checksums. BrainWeb notes that its simulations may change over time,
   so retain these details even if the provider gives no version number.
4. Verify file integrity and confirm that the selected images and any labels
   have compatible spatial dimensions, spacing and orientation before use.
   Record discrepancies and resolve them before processing.
5. Write any approved derivatives to `processed/`. Record the source checksums,
   code revision and configuration used to create them in the
   [experiment log](../docs/experiment_log.md).
