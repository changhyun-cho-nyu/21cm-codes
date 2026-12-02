1. The neutral-gas temperature is treated as physical. The paper never mentions that the simulation runs with a Jeans pressure floor and a 5 K minimum temperature. We measured the consequence in the 50 cMpc twin with the same configuration: before any star forms the box-mean temperature is already 2-4× adiabatic, and at z=15 neutral gas at 1+δ=1-2 sits at 78 K instead of 7 K, at 2-3 at 354 K instead of 10 K, while voids are pinned at 5 K. At z=8-10 the overdense neutral gas is still around 100 K against a CMB of 25-30 K. Every quantity that uses T_K or T_S above z≈8 inherits this: the "spin-temperature fluctuations dominate above z≈9.5" statement, the power minima at z≈9.0 and 8.7, the VID moments at z≥8, the 21 cm lightcone sector to z=20, and the +17 mK at z=10 in the metallicity figure. Fix: one methods paragraph stating the two floors and the measured neutral temperatures, and restricting quantitative 21 cm statements to z≲8.5.

2. "Its gas temperatures are an upper limit for the adopted X-ray sources" (line 267). The sentence attributes the excess heat to f_heat=1. In fact the voids are colder than adiabatic because the floored pressure does expansion work, and the overdense gas is hotter for the same numerical reason. The temperatures are neither an upper nor a lower limit; they are not set by the X-ray model at all above z≈10. Fix: delete, replace with the floor statement.

3. "Below z≈8 the coupling is strong and the neutral gas is heated, so T_S ≫ T_γ" (lines 768, 1355, 1707). Stated as a property of the epoch. It is a property of LUMINA's X-ray sources. His own control run gives a global signal of 2 mK at z=7 instead of 11 mK and a sign change at z=8 without them, and removes about 40% of the power at z=8. Since the paper itself calls that heating probably too efficient, the EoR amplitudes at z=6.5-8.5 carry a tens-of-per-cent model dependence that the Results never mention. Fix: "insensitive given LUMINA's X-ray heating", plus one sentence with the control-run numbers next to the power-spectrum and VID results.

4. Star-forming gas as fully neutral, then quoted as headline statistics (lines 264, 655, 1328). The renders set equation-of-state ISM cells to 100% atomic hydrogen at an unphysical effective temperature. Line 264 discloses that this gas holds 98% of the H I below z≈5.5, but the Results then describe the >100 mK tail as "rare, dense, neutral voxels" and the abstract and conclusion quote a skewness of 64 and a kurtosis of 9200 at z=5. Those are moments of a subgrid ISM field on a 0.78 cMpc grid. From his decomposition script on the production maps, these pixels give 16-23% of the mean and 21-28% of the variance at z=6.4-5.8 and 45% at z=5.5. Fix: stop the one-point statistics at x̄≈0.9, or label the later ones as ISM-dominated and drop them from the abstract.

5. The gas-cell helium amplitude is presented as the simulation's prediction without a resolution test. The abstract says "model-dependent" and the conclusion "exploratory", but nothing is quantified. The signal is 38/63/92% from gas at 1+δ>100 at z=5/4/3, which is CGM just below the star-formation threshold, exactly where the restart (+23-26% in power) and the self-shielding switch (-31%) act. Three tests exist with available products: a density cut, the 640³→1280³→cells sequence, and a gas-cell run on THESAN-1 at z≈5.5, which has six times the mass resolution. Fix: do one and quote the resulting uncertainty on the 0.09 μK peak and the k=0.1 power.

6. All statistics in real space, compared with redshift-space limits and forecasts (line 242). The text says distortions "largely average out in the volume mean", which is true for the mean but not for the spherically averaged power: in the density-dominated regime the Kaiser monopole boost is up to 1.87, and the helium signal traces density at all redshifts. The observational limits and the ps_eor sensitivities are redshift-space quantities. The redshift-space lightcones exist. Fix: one redshift-space case, or a stated factor.

7. Two different size conventions (lines 768, 867, 911). The power-spectrum peak is converted to a radius with 2.5/k, the bispectrum sign flip with π/k₃. Both are conventions; the paper's "the peak follows the MFP median to within 1.0-1.4×" holds for 2.5 and would be 1.26× larger with π. Fix: call them effective sizes with a stated calibration, not measurements.

8. MFP medians beyond the box (line 1150). Rays are stopped at 1000 cMpc in a 500 cMpc periodic box, so a ray longer than about 250 cMpc has re-traversed the same structure. A median of 107 cMpc and an 84th percentile of 292 cMpc, and the hydrogen curve rising to ~500 cMpc in the figure, are formal. The abstract's lower ratio of 1.7 comes from this regime, which the text itself says measures island spacing. Fix: clip or shade above ~250 cMpc and quote the ratio up to overlap.

9. The hybrid radiation treatment below z≈4.75. Nearly the whole helium reionisation analysed, x̄_HeIII from 0.15 to 0.93, is in the single-bin, AGN-only regime with a uniform FG09 background and no self-shielding until z=3.35. A grey bin mis-shapes He III fronts, and whether the reduced speed of light of 0.2c is still used, which would cap fast quasar fronts, is not stated. The ±20-30% steps at z=4.75 and 3.35 are a direct measure of this systematic but the He III bubble sizes and the abstract's size ratio carry none. Fix: state ĉ and quote the z<4.75 helium numbers with the systematic.

10. f_esc=0.18 in the He II Lyman band at all redshifts (line 1653). This is LUMINA's hydrogen-ionising escape fraction applied to 40.8-54.4 eV photons. Harmless for the mean, where Lyα is ≤2%, but the He III imprint in Appendix C is carried by IGM gas whose signal is 5-18% Lyα-coupled, so the "10 per cent" imprint inherits a factor-up-to-5.6 uncertainty. Fix: a sentence next to the 10% number.

Clear mistakes

11. Metallicity method (line 1707). "The global signals are computed from the gas cells of the full snapshots." The code audit traced the 13 metallicity variants to the 64 test cubes, 0.8% of the cells, applied as offsets to the whole-box fiducial; the whole-box mode was only timed. His own notes mark the cube numbers as withdrawn. The quoted +6.2/-1.4/-4.9% carry an unstated sampling error. This is the one sentence a referee with the data could call false.

12. "Helium ionization fractions are taken from the 640³ renders" (line 261). The gas-cell maps use each cell's own fractions; the renders are used for the x fields and checks only.

13. Hydrogen MFP grid (lines 226, 1124). Line 226 says the hydrogen bubble sizes use the 1280³ grids; line 1124 says 40% of rays end within a single 0.78 cMpc cell, which is the 640³ cell. One of the two is wrong, and the figure draws one resolution line for both species.

14. Sign-flip sizes 3.1, 3.2, 8.4, 14.6 cMpc (line 1159). The estimator takes the smallest k with a sign change in a three-angle window, so the result is quantised by the k grid. The helium values come from extra per-epoch k values; the next production k gives 2.4, 2.4, 6.3, 12.7. Hydrogen uses a different grid. None of this is said, and no uncertainty is given.

15. The He III/H II ratio (lines 121, 1162). 4.1/1.17 is 3.4, the text says 3.5, and the audited hydrogen median at that epoch is 1.12 cMpc, giving 3.7. The 1.17 cMpc is 1.5 cells with 40% of rays inside one cell, so the early ratio is resolution-limited.

16. "+7-9 per cent relative to its earlier trend" (lines 714, 1343). The measured step is +3%; the "trend" extrapolation is not defined anywhere.

17. "n_H ≥ 0.04 cm⁻³" (line 220). His own validation puts the restart-heated gas at 0.032-0.036.

19. Error bars that are not described. The bubble-size figure shows error bars on the power-spectrum-peak points while lines 273 and 914 say no statistical uncertainties are shown or estimated.

20. THESAN-1 comparison (line 780). Drawn as a smooth curve from nine snapshots without saying how it was interpolated, and without stating whether THESAN-1's power assumes T_S ≫ T_γ, which grid it is on, or the binning. The 5-45% differences cannot be interpreted without this.

21. Lightcone description (lines 490, 494, 500). "Decreasing redshift toward the center" describes the earlier polar figure; the current fan has z along one edge. The caption says z=20, the axis starts at 18.

22. End of hydrogen reionisation. z≈5.2 at lines 497 and 688, "z~5-6" at line 148.

23. Source hygiene. The sentence at line 976 is printed twice. The template lines remain: \usepackage{lipsum}, \cite{me}, \lipsum[10], "Write your keywords here". About 300 lines of commented-out sections reference each other and deleted figures.

24. No AI-assistance statement. His notes record that several sections were drafted in assistant sessions. The Open Journal of Astrophysics expects this to be disclosed.
