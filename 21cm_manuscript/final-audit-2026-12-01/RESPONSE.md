# Response to the final review (1 December 2026)

## Before submission

**1. Figure 6 and its text.**
- I kept the current figure with its shading, so I did not use the regenerated PNG.
- I made the caption and text precise. Panel (b) now shows the published 2σ upper limits (symbols) and each survey's own 1σ uncertainty (dotted curves), with the range between them shaded.
- The text no longer calls the 1σ curve a threshold for recovering the signal. It now says each curve is that survey's own estimate. The existing paragraph already explains that the three definitions differ (MWA thermal plus sample variance, HERA thermal, LOFAR residual after GPR).
- The caption notes that some MWA values above 5×10⁵ mK² lie outside the plotted range.
- Panel (c) is unchanged. The text now states the ps_eor settings: 10 MHz bandwidth, Δk/k = 0.4 and no wedge cut.

**2. Helium maps.**
- The archived gas-cell maps stay as the paper's product.
- Appendix A now states that they used the earlier form τ_GP^He = 6.0×10³ x_HeII [(1+z)/7]^{3/2} for S_α^He, and that the local form changes δT_b^He by less than 0.03 per cent.
- On the z = 4 continuum: you are right. The main map of full snapshot 136 used the Lyα background of render 500 (z = 4.01). The Appendix C maps use the matched render 501 (z = 4.00). The whole-box means are 0.0780146 and 0.0780261 µK, 0.015 per cent apart.

**3. Figure 12 medians.**
- I read all 23 hydrogen and 63 helium production histograms with the plotting convention of `BSD.ipynb`.
- Every quoted value matches except three roundings, now corrected:
  - He median at z = 4.0: 13.6 → 13.7 cMpc (13.67).
  - He median at x̄ = 0.9: 106 → 107 cMpc in both places (106.51).
  - Sign flip / MFP median at z = 5: 0.76 → 0.75 (3.109/4.125).
- The ratios 3.5 and 1.7 stand: 4.125/1.170 = 3.53 and 106.5/60.9 = 1.75. They follow the plotted convention. The raw bin-centre medians would give 3.7 at x̄ = 0.1.
- There is no MFP output at z = 4.75. The 5.0 and 7.5 cMpc quoted there are interpolations between z = 5.0 and 4.57, giving 4.96 and 7.45.

## Patch points adopted (rewritten in the paper's style)

- Abstract: rewritten from your version and mine. It now explains why each method is used and what each result means:
  - the spin temperatures are computed without assuming saturation;
  - the 21 cm power peaks on small scales before large scales as the ionized regions grow;
  - the 3.46 cm line is coupled mainly by collisions, so it comes increasingly from dense gas and traces the density, which is why it is evaluated in the gas cells;
  - beyond what the density predicts, the He III regions carry about 10 per cent of the large-scale power near the midpoint;
  - the 3.46 cm amplitude depends on the dense-gas coupling and the hybrid radiation treatment.

- 21 cm bimodality coefficient below 5/9 stated for the plotted interval, z = 10–5 (body and conclusions).
- 3.46 cm skewness and kurtosis now rise from z = 5 to 3.4, drop at the onset of self-shielding and rise again by z = 3 (body and conclusions).
- Spina et al.'s detection forecast is attributed to their signal model. It does not transfer directly to ours, which has about two orders of magnitude more power at k = 0.1.
- The quasar explanation of the sub-volume scatter is softened, since the VID was not conditioned on quasars.
- Methods additions:
  - the finite hydrogen optical depth;
  - the gas-cell versus grid comparison changes only the spatial averaging, not the mass resolution or subgrid model;
  - a caveat that mode correlations in a non-Gaussian field change the Gaussian sampling errors;
  - the normalized bispectrum does not depend on the field's units or mean.
- Body: averaging onto 640³ before evaluating the line retains 24, 14 and 5 per cent of the gas-cell mean and 3.1, 1.9 and 0.3 per cent of the k = 0.1 power at z = 5, 4 and 3.
- The 21 cm power minima are described as consistent with the hand-over from spin-temperature to ionization fluctuations, not as the point where the two are equal.
- Topology language: "ionized gas (He III) fills most of the volume" replaces "the topology inverts" in the hydrogen and helium bispectrum and sign-flip text. The quasar-clustering and source-population statements now say "may reflect" and "consistent with".
- Midpoint imprint: the power-spectrum section and the conclusions now give its scale, epoch and denominator. Near the midpoint, x_HeIII accounts for about 10 per cent of the power at k = 0.1 beyond its linear relation to density. In Appendix C this is 10 per cent of the total at z = 4.0, or 69 per cent of the power not linearly correlated with density.
- Comparison with Spina et al.: our 640³ value is within a factor of 6 of theirs. The text now says the remaining difference may reflect the ionization history and the spin-temperature calculation.
- Appendix A:
  - the He II escape-fraction motivation is reworded, and its frequency dependence is stated as uncertain;
  - the T_α^He bound is restated for He II gas down to about 3×10³ K, as a bound on the mean;
  - the wing-coefficient bound now says S_α^He > 0.98 with the H I coefficient and > 0.95 with the He II coefficient.
- Conclusions: the metallicity result holds at fixed gas properties, and the 3.46 cm bispectrum is positive in every configuration and redshift we computed.
- Appendix C:
  - at z = 4, saturating the dense gas would raise its contribution by 35 per cent and the mean by 22 per cent;
  - the null test removes only the quadratic density dependence;
  - the coefficients are computed in each k bin and interpolated linearly in log k to the quoted wavenumbers.
- Also adopted after a second pass through the patch:
  - the order of the 21 cm power peaks is attributed to the growth of the H II regions, not to inside-out reionization;
  - the difference from Spina et al. is attributed to averaging the gas onto a grid, not to resolution;
  - the conclusions separate strong Wouthuysen–Field coupling from T_S ≫ T_γ;
  - the MWA limits are labelled as the east–west polarization, which are the values plotted;
  - Methods state that each gas-cell map pixel is the volume-weighted mean of its cells. The map mean differs from the quoted cell mean by less than 1 per cent (0.2–0.7 per cent in every merge log);
  - pixel-scale structure matters even for modes much larger than a pixel;
  - the comparison with THESAN-1 does not separate box size from mass resolution, and the lowest wavenumber is 2π/L ≈ 0.019 h cMpc⁻¹;
  - the bispectrum sign change alone does not identify a percolation threshold or a unique size of the neutral islands;
  - a detection significance would also depend on the measured modes, the survey window and the bandpower covariance.

## Patch points not adopted, and why

Each point below is supported by a measurement, except the three marked "scope", which are decisions about what this paper covers.

- **Introduction rewrite.** I kept my paragraph and added each of your points to it:
  - Lumina is no longer called "high-resolution".
  - It names the simplified radiation treatment below z = 4.75.
  - It cites Basu et al. for the dependence of the 3.46 cm power on the assumed spin-temperature coupling.
  - It states that the gas-cell signal is compared with the same gas averaged onto the 640³ grid.
  - It says that, for helium, the statistics separate the structure set by the gas density from the imprint of helium reionization.
  - The abstract is rewritten (see "Abstract" above), and it keeps the measured He/H bubble-size ratio: the MFP medians give 3.53 at x̄ = 0.1 and 1.75 at x̄ = 0.9, hence "1.7–3.5".
- **Scope: the matched 50 cMpc X-ray/no-X-ray runs and the Jeans-floor tests in Section 4.** These are separate simulations, with a 50 cMpc box and source-free controls, that this paper does not describe. Presenting them would need their own methods section. We decided to keep cosmic-dawn calibration and no-X-ray results for separate work, and the paper makes no quantitative cosmic-dawn claim.
- **The 29–36 times per ion and the 4 per cent of the He II mass (Appendix C).** These are measured whole-box quantities:
  - He II-weighted brightness factors of 0.759 / 0.739 / 0.685 in dense gas against 0.026 / 0.021 / 0.021 in the IGM give 29.2 / 35.7 / 32.9 per ion;
  - gas above 1+δ = 100 holds 4.1 per cent of the He II mass at z = 5.
- **"The low early values come from the partly ionized gas" (helium sign flip).** The binary-field test supports it: with the same threshold as the MFP, the sign flip at z = 5 gives 6.10 cMpc, equal to the MFP mean of 6.14 cMpc.
- **The MFP figure description.** The paragraph describes every element shown in Figure 12. Your version removes that description without replacing it.
- **Basu et al. values.** These are read from their Figure 4, at the redshift z = 4.18 used in their maps, as your evidence file also notes. I kept them as approximate values (≈).
- **Angular-covariance numbers (Appendix A).** These come from a dedicated ray test (`check_angular_covariance.py`: 1000 points, 192 directions, star-forming gas masked). Directly traced J over the product of averages is 1.34 (stars) and 1.47 (AGN) at z = 6.35, and 1.024 / 1.030 at z = 5. That is up to 30 per cent at z ≈ 6.3 and at most 3 per cent at z ≤ 5. With the continuum supplying at most 2 per cent of the mean signal, the effect on δT_b^He is at most 0.3 per cent.
- **Stellar window fractions.** The quoted ≥ 94 and ≥ 96 per cent refer to the fiducial young-star mixtures. Your own integration gives 94.1–99.4 and 98.8–99.9 per cent for them. Only the single Z = 0.04 grid point drops to 92.7 per cent.
- **Describing the metallicity test through 64 sub-volumes (Appendix B).** The appendix reports the change of the mean for each metallicity. Instead of describing the sub-volumes, we reran the test on every gas cell of the full snapshots. Appendix B and its figure now use these whole-box means, and the sub-volume description is gone. The changes moved by at most 0.21 percentage points for helium and 0.03 for hydrogen. Two quoted numbers changed. The 21 cm decrease at z = 10 for Z = 0.04 is now 4.8 per cent (was 4.9), and the spread near the emission peak is 3.3 per cent (was 3.2). The 3.46 cm rise at z ≈ 5.5 for Z = 10⁻⁵ is now 1.6 per cent (was 1.7). The other values and the conclusion are unchanged.
- **Scope: the high-redshift lightcone sentence.** The lightcone is a visualization. The paper makes no quantitative cosmic-dawn claim from it.
- **The signed cross-power shares in Appendix C.** The text gives 90–100 per cent below 1+δ = 100 and about half from the IGM for z ≥ 3.4. This agrees with your table: 0.90–1.01 and 0.48–0.58 over z = 3.37–5, and 93.8 and 47.8 per cent at z = 4.

## Work you would defer

I agree that all three questions belong in separate work. The paper is written to stay within that scope.
- **Calibrated cosmic-dawn absorption history.** The paper has no global-signal section and makes no quantitative cosmic-dawn claim. The conclusions name the approximations that limit it (M1 closure, reduced speed of light, f_heat = 1, unconverged star formation at z ≳ 10) and the simulations a calibration would need.
- **Helium detection forecast.** The paper makes none. Spina et al.'s forecast is attributed to their signal model, and the conclusions name instrument and foreground modelling of the gas-cell maps as the route to a forecast.
- **Absolute helium brightness with recombination radiation.** The conclusions state that the He II Lyα background omits He III recombination photons. Appendix C bounds the dense-gas part: full coupling of the dense gas alone raises the z = 4 mean by 22 per cent. The conclusions name this as future work.

## Worth doing with the submission

Done. The local mirrors of `ps_hydro.png`, `ps_helium.png` and `matter_ps.png` now match the Overleaf exports at 10 bins per decade. Their hashes equal those in your `measurements.txt` (aabf372d…, c8e41979…, 88fa9440…).

## Further changes after a second internal audit

After your review I ran a second full audit: six independent read-only reviews, and every quoted number recomputed from the production outputs. Every number in the text now matches the data. The text changes are:
- **Abstract.** The power-spectrum peak and sign-flip statement is now limited to the H II regions.
- **Lyα sources.** The paper no longer says that stars dominate the Lyα background. The AGN share of J_α^He grows from 14 per cent at z = 5 to 58 per cent at z = 3.
- **Bubble growth.** The order of the power-spectrum peaks is attributed to the growth of the H II regions, not to inside-out reionization, and the lightcone and MFP text no longer call it inside-out. The bispectrum text keeps "inside-out" where it states that the densest regions are ionized first (the anti-correlation of density and neutral fraction), and the bubble section opens with it.
- **Survey curves.** The 1σ curves are called each survey's own uncertainty throughout, not a noise floor or threshold.
- **Bispectrum.**
  - The k = 2 stretched sign change is placed at x̄ = 0.1.
  - The conclusions give the large-scale sign change as 0.4–0.8.
  - The non-isosceles trough position is stated separately for the brightness and ionization fields.
- **Helium.**
  - The bright tail is attributed to voxels, not to dense gas alone.
  - The sub-volume quasar statement is hedged.
  - The Lyα share is quoted as "at most 2 per cent" everywhere.
  - The Spina et al. gap is "more than two orders of magnitude".
- **Methods.**
  - Gas-cell pixels are volume-weighted means of their cells, and the map mean is within 1 per cent of the cell mean.
  - The 1280³ renders are named for the hydrogen bubble sizes.
  - The interpolated MFP value at z = 4.75 is labelled.
  - The H II median is quoted as 1.17 cMpc, so that 4.1/1.17 gives the quoted ratio 3.5.
- **Style.** Undefined acronyms, prose colons and several wording points.

# Response to the second review and the submission audit (2 December 2026)

We went through all 44 changes of the submission patch against the manuscript. Most of them overlapped with fixes we had already made for the second review. Each change was checked against the code or the outputs before adoption. The paper compiles to 36 pages with no undefined references.

## Adopted
- **Cold gas (review items 1–3).** Section 2.2 now states the Jeans pressure floor and the 5 K minimum temperature, and how the floor acts on the hydrodynamic fluxes. The "upper limit" sentence is gone. 21 cm features at z ≳ 9 are treated as qualitative. The threshold follows from the gas-cell temperatures: 1 − T_γ/T_K = 0.70, 0.88 and 0.94 at z = 10.0, 8.9 and 8.0, and 640³/cells = 1.146 and 1.033 at z = 10 and 8.9. The X-ray, lightcone, power-spectrum and conclusion statements carry the same qualification ("in the fiducial heating model").
- **Star-forming gas (item 4).** We reran the decomposition on the production maps (job 31270279). Star-forming pixels give 16–23 per cent of the mean and 21–28 per cent of the variance at z = 6.35–5.83, 45 per cent of the mean at z = 5.5, and 97 per cent of the mean and 99 per cent of the variance at z = 5. These numbers are now in the VID text and the conclusions, stated as upper limits because whole pixels are classed. This reproduces your numbers.
- **Redshift space (item 6).** The text now says the power spectra are real-space predictions while the limits are measured in redshift space. For the 3.46 cm signal it gives the linear Kaiser factor, 1 + 2β/3 + β²/5 ≈ 1.4 at k = 0.1 h cMpc⁻¹ with β = f/b_rel and the measured b_rel = 1.7–2.0 (Kaiser 1987), and says it does not apply on small scales. No factor is given for 21 cm, whose fluctuations are set mainly by the ionization field.
- **Size conventions (items 7, 14, 15, 19).**
  - The top-hat calibration 2.46/k is stated, together with the 28 per cent difference for π/k.
  - The k grids of the sign flip are described, with the z = 5.0 example (2.4 cMpc).
  - The binary value is corrected to 6.3 cMpc.
  - The early H II median is now stated as 1.5 cells, so the early ratio is limited by resolution.
  - The error bars are described in the caption.
- **MFP cap and periodic box (item 8).** Percentiles that reach the cap are lower limits. At z = 3.44, 21 per cent of the He rays are longer than half the box (250 cMpc), so the upper tail there is only indicative. Our own check confirms that the medians are unaffected.
- **Reduced speed of light (item 9).** ĉ = 0.2c on both sides of the restart (RSLAFactor in both runs).
- **f_esc and the imprint (item 10).** The 10 per cent share is stated as depending on the He II Lyman-band model. The effect of f_esc on it is not measured.
- **Metallicity (item 11).** The hydrogen claim is narrowed to the mean signal. The whole-box rerun is finished, and every variant is now computed over all gas cells of each full snapshot. Appendix B describes this method, and its figure and numbers come from the rerun (see the sub-volume point above). The fiducial wording in Section 2.2 and the conclusion needed no change.
- **Items 12, 13, 16, 17, 20–23.**
  - He fractions: the renders are named for the ionization-field statistics only.
  - The 1280³ grid is named for the power-spectrum size estimate only.
  - The restart step is now "+3 per cent after a 4 per cent decline".
  - The restart density is now n_H ≳ 0.03 cm⁻³.
  - The THESAN-1 description (1024³, saturated T_S, interpolation, binning) is added.
  - The lightcone geometry and the end of reionization are corrected.
  - The duplicate sentence and `\usepackage{lipsum}` are removed.
- **Survey curves (Figure 6).** They are now "survey reference values", with the definition for each survey. The MWA table gives no confidence level for its noise terms, and LOFAR's table has no error column, so "1σ" was not justified for either. This reverses our earlier wording. We use your replacement figure, which shows all 52 limits.
- **AI statement (item 24).** Added in our own wording.

## Changed from the patch
- **S_α^He.** We keep "in all gas that is not star-forming". Our worst-case bound covers all non-star-forming gas (densest gas below the star-formation threshold at T = 3×10³ K gives S ≥ 0.951 at z = 3), so the restriction to sampled cells is not needed.
- **Angular correlation.** We keep a bound where it holds: at z ≤ 5 the change is ≤ 3 per cent on a continuum that gives ≤ 2 per cent of the signal. At z ≈ 6.3 we say the correction is not propagated.
- **Abstract.** We keep "as expected from rare quasars" and the conclusions' wording of the imprint statistic.
- **Box size.** We add that the lowest k of the compared limits (0.076 h cMpc⁻¹) is four times the fundamental mode.
- **Style.** Sentences with two facts were split.

## Not done
- No universal cut at z = 8.5 (item 1), no redshift-space simulation output (item 6; a linear factor is stated instead), and no resolution test of the 3.46 cm amplitude (item 5). Item 5 remains the main unquantified uncertainty of the helium results.

## Corrections after a coverage check (2 December 2026, afternoon)

The manuscript was checked again against the first final audit, the second internal audit, the second review and the submission audit. Four points we had reported as done were not, or not completely, in the text. They are now fixed.
- **Sign flip and MFP median (§3.5.2).** The sentence with the corrected ratios had been lost in a later rewrite. It is restored: "These sizes are 0.75 and 0.64 times the MFP median of 4.1 and 5.0 cMpc", followed by the note that the MFP value at z = 4.75 is interpolated. The conclusions' statement that the early sign flip lies below the MFP median is again supported in the body.
- **Topology wording.** Two sentences in the hydrogen bispectrum text still used "topological inversion". They now say that the 21 cm bispectrum changes sign over a similar range of ionized fractions as the x_HI bispectrum, and that both fields change from negative to positive as reionization completes.
- **Appendix C.1.** The full-saturation numbers (35 and 22 per cent) had been inserted in the middle of the argument. The paragraph now gives the measured factors (0.76, 0.74, 0.69), then the near-linear scaling with the He II density, then the full-saturation bound. "(1 − T_γ/T_S) → 1" and "no stronger coupling per ion" are removed.
- **Figure 12 caption.** The error bars are described as computed: the mode-count noise scatter and half the change in radius between smoothing widths of 0.04 and 0.16 dex, added in quadrature. The open circles "likely" reflect the spacing of the ionized regions, as in the text.

