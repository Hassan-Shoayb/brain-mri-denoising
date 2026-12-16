# Decision log

Add a dated entry when a decision changes. Keep the earlier entry and link
the replacement to it so that a reader can reconstruct which choices applied
at a given time. Mark a research proposal as approved only after Shaibu Hassan
confirms it. An implemented engineering choice does not establish a research
method.

| Date | Decision | Reason | Status | Potential implications |
| --- | --- | --- | --- | --- |
| 2026-12-16 | Limit Milestone 1 to software setup, documentation and synthetic checks. | The researcher requested a review before experimental work. | Approved scope | Dataset acquisition and experimental code must wait for further instructions. |
| 2026-12-16 | Manage the isolated Python environment with uv and track `uv.lock`. | A shared lock records dependency versions for repeatable installation. | Implemented engineering choice | Review and verify lock changes before adopting a new environment. |
| 2026-12-16 | Use 42 as the default random seed in `configs/default.yaml`. | The researcher specified a provisional value for repeatable setup checks. | Provisional default | Record the actual seed for each future experiment. |
| 2026-12-16 | Consider simulated T1-weighted BrainWeb MRI and the candidate methods and measures in the [overview](research_overview.md). | The study asks whether image-quality improvements agree with anatomical detail preservation. | Proposed, awaiting researcher approval | Data selection and evaluation definitions remain open. No experimental settings have been fixed. |
| 2026-12-16 | Make the GitHub repository public. | Shaibu Hassan requested public access to the project. | Approved and implemented | Anyone can read the code, documentation and Git history. Dataset publication still requires separate approval. |
| 2026-12-16 | Continue from the supervisor-approved foundation to Milestone 2. | The researcher authorized acquisition and technical validation after review. | Approved scope | The Milestone 1 hold on acquisition is lifted for this selection only. The literature review continues and experiments remain pending. |
| 2026-12-16 | Approve the [BrainWeb selection](dataset_validation.md) from the earlier T1 proposal, including the matching discrete model. | The selection holds the anatomical model, acquisition protocol and nominal spacing constant across noise levels. | Approved for technical validation | Treat the images as simulations of one phantom. Algorithm and metric decisions remain provisional. |
| 2026-12-16 | Check the 0% and 5% T1 images and discrete model before acquiring the 1%, 3%, 7% and 9% images. | Verify scaling, physical alignment and tissue labels on the pilot first. | Required by researcher | Stop if any pilot discrepancy remains unresolved. Keep all volumes and inspection figures out of the public repository. |
| 2026-12-16 | Retain the Milestone 1 foundation and [Milestone 2 collection](dataset_validation.md). | The supervisor approved both milestones. All six dataset inspection figures have been visually reviewed. | Supervisor-approved | Reuse the verified files and preserve the original geometry. |
| 2026-12-16 | Authorise Milestone 3A for [GM–WM evaluation regions](anatomical_regions.md). | The revised study focuses on grey–white matter boundary preservation. | Approved scope | Construct, validate and inspect the regions only. Denoising experiments and metric implementation await separate approval. |
| 2026-12-16 | Use four-connected GM–WM contacts within each of the 181 axial slices. | This matches the approved independent 2D axial processing strategy. | Approved definition | Count each pair once and each boundary voxel once. Exclude diagonal and between-slice contacts. The remainder of the GM and WM union is non-interface tissue. |
