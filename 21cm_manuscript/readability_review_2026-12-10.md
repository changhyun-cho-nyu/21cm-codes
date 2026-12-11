# Readability review: long paragraphs to split or simplify (2026-12-10)

Source: local `oja_template.tex` of 2026-12-09 20:14. Line numbers refer to that file and will drift if the Overleaf version has changed since.
Word counts exclude citations and math. The abstract and acknowledgments are left out on purpose.

Tier A paragraphs cover two or three topics and split cleanly. Tier B paragraphs are one topic but are built from very long sentences.
"Split at" names the sentence that should open the new paragraph.

## Tier A: paragraphs that cover two or three topics

| # | Where (line) | First words | Size | Split at | Why |
|---|---|---|---|---|---|
| A1 | §2.4 Brightness temperature (279) | "For the gas-cell 3.46 cm maps, each cell is assigned…" | 198 w, 11 s | (1) "We compute the power spectrum of the fractional fluctuation…" (2) "We do not show sampling errors…" | Three topics: how the maps are gridded, how Δ² is defined and binned, and the errors and bispectrum |
| A2 | §2.4 (262) | "The 3.46 cm signal requires one additional step." | 187 w, 8 s, longest sentence 47 w | (1) "Star-forming cells follow the effective equation of state…" (2) "All 3.46 cm maps and statistics in this paper…" | The "We therefore compute δT_b^He for each of the ≈ 2.1×10¹¹ gas cells…" sentence holds the cell values, n_e, J_α and the averaging at once. Split it into "We compute…" and "We then average it onto the 640³ grid, weighted by cell volume" |
| A3 | §3.1 Lightcone (504) | "The x_HII sector shows ionized bubbles…" | 206 w, 13 s | "The x_HeII sector shows He III bubbles…" | Hydrogen sectors, then helium sectors |
| A4 | §3.2 Hydrogen VID statistics (663) | "At z ≳ 8, the skewness and excess kurtosis are small…" | 206 w, 14 s | "About 10³ voxels brighter than 300 mK…" | The moment evolution, then the rare-voxel and star-forming-gas caveat |
| A5 | §3.3 Hydrogen power spectrum (781) | "Panel (c) follows Δ²_H at the two wavenumbers…" | 213 w, 15 s | "After the minimum both modes rise…" | The minimum and its interpretation, then the two peaks |
| A6 | §3.4 Hydrogen isosceles bispectrum (929) | "Because larger wavenumbers probe smaller physical scales…" | 233 w, 13 s | (1) "For each epoch, we therefore compute the bispectrum at several k₁ = k₂." (2) "The sign change alone does not identify a percolation threshold…" | Why several k, the procedure, then the limits and precision |
| A7 | §3.5 Helium bubble statistics (1175) | "For the bispectrum sign flip, we use the same procedure…" | 218 w, 16 s, many numbers | "The low early values come from the partly ionized gas…" | The results on the continuous field, then the binary-field test. Keep the last sentence ("As in hydrogen reionization…") with the second part |
| A8 | §3.5 Bubble size evolution (1119) | "To bridge this gap, we pursue two Fourier-space…" | 183 w, 11 s | (1) "From three-point statistics, the isosceles bispectrum sign flip…" (2) "Each statistic gives an effective size…" | Power-spectrum method, bispectrum method, then the conventions. The opening also has the dangling "To bridge this gap" (fix sent 2026-12-09) |
| A9 | §4.2 Large volumes, helium (1231) | "The radiation physics makes this requirement stronger." | 174 w, 9 s | "This requirement is compounded by the radiation physics." (the mid-paragraph sentence) | Two reasons: the rarity and clustering of quasars, and the larger He III regions. This also fixes the misplaced opening sentence reported 2026-12-09 |
| A10 | §5 Conclusion (1368) | "The results emphasized here are the ionization topology…" | 208 w, 10 s | "Several numerical approximations limit the modeling…" | Where the results are insensitive to T_S, then the approximations and what future runs need |
| A11 | App. A, IGM transmission (1592) | "Photons in the He II Lyman band (40.8–54.4 eV)…" | 204 w, 10 s | "Using the product of the shell-averaged emissivity…" | Method, then the angular-correlation test |
| A12 | App. A, stellar emissivity (1648) | "The term ε_b(ν, z) is the stellar spectral energy distribution…" | 253 w, 11 s (longest paragraph in the paper) | "Instead, we sum the SEDs over the metallicity distribution…" (start the new paragraph with "We therefore sum…") | Why metallicity matters, then how the sum is built. Split the 46-word w_j sentence ("…where w_j is the fraction… with each star assigned to its two neighboring tabulated values, linearly in log Z") into two sentences |
| A13 | App. A, hot ISM and HMXBs (1694) | "Lumina also includes X-ray emission from the shock-heated diffuse ISM…" | 197 w, 8 s, mean 25 w per sentence | "Integrating these SEDs over the H I and He II Lyman bands…" | The source models, then the photon budget. The normalization sentence ("The hot ISM is modeled with… and the HMXBs with… with the normalization corrected in… and the metallicity-dependent luminosity of…") should be one sentence for the hot ISM and one for the HMXBs |
| A14 | App. A, J_α definitions (1571) | "where i ∈ {H, He} labels the species, f_rec(n)…" | 184 w, 6 s, longest sentence 64 w | "The emissivity includes the stellar populations…" | The 64-word "where…" clause defines f_rec, n_max, the He II branching argument and z_max at once. End it after the species label and give f_rec and z_max a sentence each. Then a new paragraph on what the emissivity includes and omits |
| A15 | App. D.2, imprint definitions (1841) | "Here r_Hex is the cross-correlation coefficient…" | 172 w, 9 s | "At z = 4.0, the main 3.46 cm map uses the He II Lyα background of the adjacent output…" | The last three sentences are a separate technical note (z = 4.00 vs 4.01 background, 0.015 per cent). Give them their own short paragraph or a footnote |
| A16 | App. D.2, null test (1857) | "The coefficient r_p removes only the part of each field…" | 200 w, 12 s | "For the null maps of every cut, at most 4×10⁻³ of the power…" | Why a null test and how it is built, then the results and their limits |

## Tier B: one topic, long sentences

| # | Where (line) | First words | Size | What to simplify |
|---|---|---|---|---|
| B1 | §1 Introduction, first paragraph (135) | "The onset of Cosmic Dawn and the subsequent Epoch of Reionization…" | 176 w, 6 s, mean 29 w | "Reionization completes when… near z ∼ 5.3–5.7…, making the completion redshift a sensitive integrated measure…" carries two facts. The last sentence still has "uniquely sensitive window into the interplay…, making it…" (I1/I2 of the AI-tone list, not applied) |
| B2 | §1, 21 cm line (138) | "The 21 cm line of neutral hydrogen traces the IGM…" | 190 w, 7 s, mean 27 w | Could split at "Because of this low energy scale…" (the physics of the line, then why it reaches the diffuse IGM). The last three sentences say the same thing three times (low threshold, cold diffuse IGM, whole volume) |
| B3 | §1, modeling approaches (173) | "Interpreting and reproducing 21 cm and 3.46 cm observations…" | 189 w, 8 s | The "Related tools such as SimFast21, bears and grizzly extend similar methodologies, either through… or…" sentence is about 40 words. Could split before "Approaches that couple galaxy formation prescriptions…" |
| B4 | §2.2 Radiative transfer (221) | "For hydrogen reionization (z > 4.75), the radiation field is discretized…" | 181 w, 10 s | Split at "Below z = 4.75, the focus shifts…" (above vs below the switch). The last two sentences ("Together, these components model… continuously…" and "The radiative transfer is fully multi-frequency above z = 4.75 and hybrid below") repeat the paragraph and can go |
| B5 | App. A, effective SFRD (1655) | "where ℓ_j(τ) is the BPASS photon emission rate…" | 180 w, 6 s, mean 30 w | Every sentence is long. The window sentence ("The window τ_max is 300 Myr… which contain ≥ 94 and ≥ 96 per cent…") and the last sentence (spectral-shape bias) can each become two |
| B6 | §4.1 Foregrounds (1194) | "A primary challenge in detecting the 21 cm and 3.46 cm signals…" | 177 w, 7 s, mean 25 w | The "(1) foreground avoidance… and (2) foreground subtraction…" sentence could become two sentences. "complementary" is still there |
| B7 | §4.1 VID in observations (1206) | "The VID statistics in Section 3.2 describe the intrinsic real-space field." | 170 w, 10 s | The "Nevertheless, forward-modeled wedge-cut imaging demonstrates that HERA…, while SKA1-Low granulometry shows…" sentence joins two results with "while". Make it two sentences |

## Checked and left alone

- §2.1 Simulation overview (207, arepo numerics): long but a standard methods list.
- §3.2 VID interpretation (624): the user kept the VID opening on purpose (2026-12-02).
- §3.3 and §3.2 helium PS and VID paragraphs (809, 820, 696, 717, 722): 150–175 words, but already in short sentences.
- App. D.1 (1805) and D.2 results (1852): one topic each, short sentences.
- Abstract and acknowledgments.
