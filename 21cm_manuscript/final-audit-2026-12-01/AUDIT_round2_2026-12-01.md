# Second full audit, 1 December 2026

**Status (1 December, evening).** All items were applied in commit 1d0c597, with these exceptions, which are the user's choices:
- **Item 26:** only the eight running-prose colons were changed. Colons that introduce enumerations (l.1176, 1390, 1424), equations and lists, and those in captions and the section title, were kept.
- **Item 32.13:** the isotope shift is now 13 km/s.
- **Line 1160:** option A, the H II median quoted as 1.17 cMpc.
- **Added in the final check:** MFP defined at first use (l.1013).
- **Introduction:** three sentences added after the check, covering the simplified radiation treatment, Basu et al. and the grid comparison.

Every number flagged in Part 4 was recomputed on ORCD (JALPHA_NOTES §9). The paper compiles to 36 pages with no undefined references.

Six independent read-only reviews of the current `oja_template.tex`:
- Three checked coverage of every earlier report: `audit_report_2026-10-06.md`, `issues_for_authors.md` with `_v2.md`, and `LUMINA_scientific_review_and_revision_plan.pdf`. The final audit was checked item by item earlier today.
- Three audited the text fresh: front matter, methods and Appendices A–B; hydrogen results; helium results, Discussion, Conclusions and Appendix D.

Every item below was checked against the current text. Numbers were checked against `cell_test_summary.csv`, `JALPHA_NOTES.md`, `CLAUDE.md`, the code, or the auditor's `checks/measurements.txt` (which source is named in each case). Line numbers are those of the current file.

## Part 1. Coverage of the earlier reports

All result-changing items (A level) of the three earlier reports are CLOSED or OBSOLETE. They concerned the global signal, the adiabatic reference, f_heat curves, the AGN SED, bispectrum units, redshift space, MFP units and the shell kernel.

The items still open in those reports are included in Part 2 (marked "earlier report"). The remaining process items are in Part 3.

`21cm_manuscript/reviews` links to another user's directory on ORCD, so it was not read.

## Part 2. Text fixes (Old / New)

### Errors and inconsistencies a referee would catch

**1. Abstract (l.121).** The power-spectrum peak and sign flip follow the median only for hydrogen. For helium, the peak is three times the median and the early sign flip is below it (l.1153, l.1157, conclusions). Raised by three reviewers.
- Old: `Before the ionized regions overlap, the ionized-fraction power spectrum peak and the bispectrum sign flip follow the median size of these regions.`
- New: `Before the \ion{H}{2} regions overlap, the ionized-fraction power spectrum peak and the bispectrum sign flip give sizes close to the median size of these regions.`

**2. l.1558. "Stars dominate the Lyα background" is false for He II at low z.** The AGN share of J_α^He is 14, 38 and 58 per cent at z = 5, 4 and 3 (CLAUDE.md; the box means in `measurements.txt` agree).
- Old: `The emissivity includes the stellar populations (Section~\ref{sec:stars}), which dominate the Ly$\alpha$ background, and AGN (Section~\ref{sec:others}).`
- New: `The emissivity includes the stellar populations (Section~\ref{sec:stars}) and AGN (Section~\ref{sec:others}). The AGN share of $J_\alpha^\mathrm{He}$ grows with time, from 14 per cent at $z = 5$ to 58 per cent at $z = 3$.`

**3. l.695. "Dense gas gives most of the mean" contradicts the 38 per cent at z = 5** (Appendix D, conclusions). The bright voxels do carry most of the mean (l.1227).
- Old: `Such gas gives most of the mean signal.`
- New: `Such voxels give most of the mean signal.`

**4. l.894. The k = 2 stretched sign change is at x̄ = 0.1, not 0.2.** The hydrogen sign-flip size at x̄ = 0.1 (1.17 cMpc) comes from k = 2: π/(2k) to π/(√3 k) is 1.16–1.34 cMpc.
- Old: `at $\bar{x}_\mathrm{H\,II} \approx 0.4$, 0.3 and 0.2 for $k_1 = k_2 = 0.5$, 1 and $2\,h\,\mathrm{cMpc}^{-1}$.`
- New: `at $\bar{x}_\mathrm{H\,II} \approx 0.4$, 0.3 and 0.1 for $k_1 = k_2 = 0.5$, 1 and $2\,h\,\mathrm{cMpc}^{-1}$.`

**5. Conclusions (l.1327). "Change sign near 0.5" is less precise than the body.** l.891 says negative everywhere until x̄ ≈ 0.4 and positive everywhere from 0.8 at k = 0.2.
- Old: `On large scales and at intermediate configurations, the $x_\mathrm{H\,I}$ and 21\,cm bispectra change sign near $\bar{x}_\mathrm{H\,II} \approx 0.5$, when the ionized regions become the dominant phase.`
- New: `On large scales, the $x_\mathrm{H\,I}$ and 21\,cm bispectra turn from negative to positive between $\bar{x}_\mathrm{H\,II} \approx 0.4$ and 0.8, as the ionized regions become the dominant phase.`

**6. l.766. "(panel b)" for z ≳ 9.5, but panel (b) shows only z = 9.2–5.8** (caption l.738).
- Old: `both modes are dominated by spin-temperature fluctuations (panel b).`
- New: `both modes are dominated by spin-temperature fluctuations (panel c).`

**7. l.1166. "The power spectrum peak reflects the clustering of the ionized regions" contradicts l.1125 and the abstract**, which say that for hydrogen it follows their size.
- Old: `The power spectrum peak reflects the clustering of the ionized regions.`
- New: `For hydrogen, the power spectrum peak follows the size of the ionized regions until they overlap. For helium, and after overlap, it may reflect their clustering.`

**8. Inside-out remnants (same reasoning as the l.766 fix you made today).**
- l.495 Old: `The $x_{\rm H\,II}$ sector shows ionized bubbles forming around overdense regions from $z \sim 13$. They grow and merge, following inside-out reionization, until the IGM is almost fully ionized at $z \approx 5.2$.`
- l.495 New: `The $x_{\rm H\,II}$ sector shows ionized bubbles appearing from $z \sim 13$. They grow and merge until the IGM is almost fully ionized at $z \approx 5.2$.`
- l.909 Old: `corresponding to larger physical scales and tracking the bubble growth characteristic of inside-out reionization.`
- l.909 New: `corresponding to larger physical scales. This tracks the growth of the ionized regions.`
- l.1122 Old: `This evolution reflects the progressive expansion and merger of ionized regions in an inside-out reionization scenario.`
- l.1122 New: `This evolution reflects the expansion and merger of the ionized regions.`

**9. l.1182. "About two orders of magnitude less power" understates 3.2×10⁻⁴ against 10⁻⁶ (a factor of 320).**
- Old: `Their model has about two orders of magnitude less power at`
- New: `Their model has more than two orders of magnitude less power at`

**10. l.1227. The redshifts are 9.2 and 5. Only the ionized fraction matches.** The auditor proposed the same fix.
- Old: `This redshift matches the hydrogen case, with $\bar{x}_\mathrm{He\,III} = 0.1$.`
- New: `This epoch matches the hydrogen case in ionized fraction, with $\bar{x}_\mathrm{He\,III} = 0.1$.`

**11. l.1209. The quasar claim was softened at l.1227 but not here.**
- Old: `In the 3.46\,cm VID, this variance appears in the faint voxels of the first \ion{He}{3} regions (Figure~\ref{fig:subbox} b). Their number in a 100\,cMpc sub-volume depends on whether it contains one of the rare quasars.`
- New: `In the 3.46\,cm VID, this variance appears in the faint voxels of the low-density IGM and of the first \ion{He}{3} regions (Figure~\ref{fig:subbox} b). Their number in a 100\,cMpc sub-volume likely depends on whether it contains one of the rare quasars.`

**12. l.1215. Today's 2π/L sentence broke the "therefore".** Move it after the absorber sentence.
- Old: `Its lowest nonzero wavenumber is $2\pi/L \approx 0.019\,h\,\mathrm{cMpc}^{-1}$. The smallest absorbers that regulate the ionizing MFP are therefore only partly resolved.`
- New: `The smallest absorbers that regulate the ionizing MFP are therefore only partly resolved. Its lowest nonzero wavenumber is $2\pi/L \approx 0.019\,h\,\mathrm{cMpc}^{-1}$.`

**13. l.686. The Appendix pointer now follows the grid sentences, and the Lyα share is quoted as "1–2" here but "at most 2" elsewhere** (gas cells give 1.4 / 2.0 / 0.34 per cent).
- Old: `The \ion{He}{2} Ly$\alpha$ background adds only 1--2 per cent to the mean signal. At these redshifts the 3.46\,cm signal is therefore a tracer of the gas density.`
- New: `The \ion{He}{2} Ly$\alpha$ background adds at most 2 per cent to the mean signal. At these redshifts the 3.46\,cm signal is therefore a tracer of the gas density (Appendix~\ref{app:he_density}).`
- Then delete the paragraph's last sentence: `Appendix~\ref{app:he_density} quantifies this relation.`

**14. l.1705 and l.1646. "Saturated" and "once x_α ≫ 1".** These need T_S ≫ T_γ (heated gas as well), as at l.1353. Appendix B itself shows a 4.9 per cent change at z = 10.
- l.1705 Old: `There the Wouthuysen--Field coupling is saturated, and the global signal from the grid agrees with that from the gas cells to about 1 per cent at $z = 8$.`
- l.1705 New: `There the Wouthuysen--Field coupling is strong and the neutral gas is heated, so $T_S^\mathrm{H} \gg T_\gamma$. The global signal from the grid agrees with that from the gas cells to about 1 per cent at $z = 8$.`
- l.1646 Old: `These would lower $J_\alpha^{\mathrm{H}}$ by a modest factor but have little effect on $\delta T_b^{\mathrm{H}}$ once $x_\alpha^{\mathrm{H}} \gg 1$ (Appendix~\ref{sec:metallicity}).`
- l.1646 New: `These would lower $J_\alpha^{\mathrm{H}}$ by a modest factor. They have little effect on $\delta T_b^{\mathrm{H}}$ once the coupling is strong and the gas is heated (Appendix~\ref{sec:metallicity}).`

**15. l.262 and l.224. "Finest description available" and "we use the 640³ grids" conflict with l.1101**, where the hydrogen bubble sizes use the 1280³ renders.
- l.262 Old: `To make the predicted signals as accurate as the data allow, we use the finest description available for each line.`
- l.262 New: `We choose the description of the gas separately for each line.`
- l.224 Old: `of which we use the $640^3$ grids (cell width $0.78$\,cMpc), and full snapshots that store every gas cell.`
- l.224 New: `of which we use the $640^3$ grids (cell width $0.78$\,cMpc) and, for the hydrogen bubble sizes, the $1280^3$ grids. It also writes full snapshots that store every gas cell.`

**16. l.201. "Large ionized regions (∼20 cMpc)" matches no size in your figures.** The MFP median reaches 61 cMpc, and the power-spectrum peak saturates at 13 cMpc.
- Old: `large ionized regions ($\sim 20$\,cMpc)`
- New: `large ionized regions (tens of cMpc)`

**17. l.1209. A causal claim without the treatment caveat** (compare l.1160).
- Old: `The long mean free paths of hard ($>54.4$\,eV) photons produce \ion{He}{3} regions systematically larger than \ion{H}{2} regions`
- New: `In \lumina, the \ion{He}{3} regions are systematically larger than the \ion{H}{2} regions`
- Check that the rest of that sentence still reads correctly.

**18. l.756 and l.759. The 1σ curves are still called "noise floor", "thresholds" and "sensitivity floors".** The LOFAR 1σ is residual foreground power, and RESPONSE.md says the text calls them uncertainties.
- l.756 Old: `the associated $1\sigma$ noise floor (dotted curves and shaded bands), the latter being each survey's own estimate of its $1\sigma$ uncertainty.`
- l.756 New: `each survey's own estimate of its $1\sigma$ uncertainty (dotted curves, with the range between them shaded).`
- l.759 Old: `These thresholds are not directly comparable across experiments.`
- l.759 New: `These $1\sigma$ uncertainties are not directly comparable across experiments.`
- l.759 Old: `survey-specific sensitivity floors rather than a single uniform curve.`
- l.759 New: `survey-specific estimates rather than a single uniform curve.`
- The figure legend says "1σ noise floor". That is your figure.

**19. l.980 against l.766 and l.918. The z = 9.2 fluctuations are attributed three ways.** The k = 0.5 minimum (the hand-over) is at z = 9.0, so at z = 9.2 the spin temperature is not dominant on its own.
- Old: `the $z = 9.2$ curve deviates because the 21\,cm fluctuations at this redshift come mainly from spin-temperature variations.`
- New: `the $z = 9.2$ curve deviates because the 21\,cm fluctuations at this redshift are set by the density and spin-temperature fields rather than by the ionization topology.`

**20. l.1801 against l.1782. The same epoch (x̄ ≈ 0.6) is "near" and "after" the midpoint.**
- l.1801 Old: `near the midpoint of helium reionization ($\bar{x}_\mathrm{He\,III} \approx 0.6$)`
- l.1801 New: `shortly after the midpoint of helium reionization ($\bar{x}_\mathrm{He\,III} \approx 0.6$)`

**21. l.1760. The figure that shows density tracing is fig:he_density** (label at l.1788), not fig:ps_helium.
- Old: `The 3.46\,cm signal mostly follows the gas density (Figure~\ref{fig:ps_helium}).`
- New: `The 3.46\,cm signal mostly follows the gas density (Figure~\ref{fig:he_density}).`

**22. l.396. The section introduction claims more than the results.** The lightcone is a visualization (l.268), and the size methods give different effective sizes (l.1166).
- Old: `We begin by tracing the light cone evolution of the hydrogen and helium brightness temperatures, establishing the baseline thermal and ionization timeline across cosmic history.`
- New: `We begin with a lightcone view of the hydrogen and helium brightness temperatures and ionized fractions.`

**23. l.959. "As the neutral gas fragments into isolated islands" contradicts l.894** ("before the neutral gas has fragmented").
- Old: `The positive rise therefore reflects direct cross-scale coupling between $r_1$ and $r_2$ as the neutral gas fragments into isolated islands.`
- New: `The positive rise therefore reflects direct cross-scale coupling between $r_1$ and $r_2$ in the remaining neutral gas.`

**24. l.638 against l.653. "Markedly asymmetric, non-Gaussian" at z ≳ 9 against "mildly non-Gaussian"** (skewness about 1).
- Old: `the VID exhibits a markedly asymmetric, non-Gaussian shape.`
- New: `the VID is already asymmetric.`

**25. l.1125. "At or slightly above the median".** The power-spectrum peak is 1.1–1.4 times the median at x_HI = 0.9–0.6 (JALPHA_NOTES table, converted to cMpc).
- Old: `In this range, they lie at or slightly above the median and below the mean.`
- New: `In this range, they lie between 1.0 and 1.4 times the median and below the mean.`

### Minor and style

**26. Colons in prose.**
- **l.625** Old: `reveals a direct morphological correspondence: the growth of ionized regions determines` → New: `reveals a direct morphological correspondence. The growth of ionized regions determines`
- **l.671** Old: `Two factors set this amplitude: the low abundance` → New: `Two factors set this amplitude. These are the low abundance`
- **l.674** Old: `a map of the \ion{He}{2} regions: its cross-correlation coefficient` → New: `a map of the \ion{He}{2} regions. Its cross-correlation coefficient`
- **l.980** Old: `offer complementary windows into the EoR: $x_\mathrm{H\,I}$ isolates` → New: `offer complementary windows into the EoR. $x_\mathrm{H\,I}$ isolates`
- **l.1176**
  - Old: `This separation enables two complementary strategies: (1) foreground avoidance, which restricts the analysis to the EoR window, and (2) foreground subtraction, which models and removes the contaminating emission directly.`
  - New: `This separation enables two complementary strategies. Foreground avoidance restricts the analysis to the EoR window. Foreground subtraction models and removes the contaminating emission directly.`
- **l.1390** Old: `three competing physical processes: (1)` → New: `three competing physical processes. These are (1)`
- **l.1424** Old: `three primary interaction channels: (1)` → New: `three primary interaction channels. These are (1)`
- **l.1635** Old: `dominate the \ion{He}{2}-band output: at $z = 5$,` → New: `dominate the \ion{He}{2}-band output. At $z = 5$,`
- **l.1637**
  - Old: `but over its lifetime: over $\sim 100$\,Myr in the \ion{H}{1} band, which is dominated by B stars, and much faster in the \ion{He}{2} band, which is dominated by the hottest and shortest-lived stars.`
  - New: `but over its lifetime. In the \ion{H}{1} band, which is dominated by B stars, this takes $\sim 100$\,Myr. The \ion{He}{2} band is dominated by the hottest and shortest-lived stars and is emitted much faster.`
- **l.1637 (second colon)** Old: `while the SFRD rises: for the global` → New: `while the SFRD rises. For the global`
- **l.1664** Old: `in its radiative transfer: the hot interstellar medium` → New: `in its radiative transfer. These are the hot interstellar medium`
- **Bispectrum lead-ins (l.828, 838, 846, 861).** End each sentence with a full stop or comma instead of the colon.
- **Captions (l.633, l.681)** Old: `Top (a): The` → New: `(a) The`. Old: `Bottom (b): The` → New: `(b) The`.
- **Caption (l.488)** Old: `From left: the` → New: `From left to right, the panels show the`
- **Section title (l.1172)** Old: `Observational challenges: foregrounds and signal separation` → New: `Foregrounds and signal separation`

**27. Acronyms at first use.**
- l.138 Old: `interactions with CMB photons` → New: `interactions with cosmic microwave background (CMB) photons`
- l.148 Old: `associated with quasars and AGN` → New: `associated with quasars and active galactic nuclei (AGN)`
- l.185 Old: `AGN, and the hot ISM` → New: `AGN, and the hot interstellar medium (ISM)`
- l.1558 Old: `The hot ISM and HMXBs, which` → New: `The hot ISM and high-mass X-ray binaries (HMXBs), which`

**28. Sub-volume caption and text (l.1198, l.1224).**
- l.1198 Old: `\caption{Cosmic variance of the brightness temperature probability distribution function (VID). Panel (a) shows the hydrogen 21\,cm VID at $z=9.2$ ($x_{\rm HII} = 0.1$), and panel (b) shows the helium 3.46\,cm VID at $z=5$ ($x_{\rm HeIII} = 0.1$) from the gas-cell-level map.`
- l.1198 New: `\caption{Sub-volume scatter of the brightness temperature probability distribution function (VID). Panel (a) shows the hydrogen 21\,cm VID at $z=9.2$ ($\bar{x}_\mathrm{H\,II} = 0.1$), and panel (b) shows the helium 3.46\,cm VID at $z=5$ ($\bar{x}_\mathrm{He\,III} = 0.1$) from the gas-cell map.`
- l.1224 Old: `(corresponding to $x_{\rm H\,II} \approx 0.1$)` → New: `(corresponding to $\bar{x}_\mathrm{H\,II} \approx 0.1$)`

**29. Bubble-size caption (l.1112).** Define the axes. The text uses x_HI and x_HeII, the conclusions use x̄_HII and x̄_HeIII.
- After `are shown for comparison.` add: `The bottom axes give the volume-weighted neutral fractions $x_\mathrm{H\,I} = 1 - \bar{x}_\mathrm{H\,II}$ and $x_\mathrm{He\,II} = 1 - \bar{x}_\mathrm{He\,III}$.`

**30. l.1119. Say "volume-weighted"** (as at l.1143 for helium).
- Old: `Ionized cells are identified with a threshold $x_\mathrm{H\,II} > 0.5$,`
- New: `Ionized cells are identified with a volume-weighted threshold $x_\mathrm{H\,II} > 0.5$,`

**31. l.1157. The z = 4.75 MFP value is interpolated.** There is no MFP output there.
- After `These sizes are 0.75 and 0.64 times the MFP median of 4.1 and 5.0\,cMpc.` add: `The MFP value at $z = 4.75$ is interpolated between the neighbouring outputs.`

**32. Smaller items.**
- l.1122: `$\approx 40\%$` → `about 40 per cent`.
- l.271: `the sample variance of one $k$ bin is` → `the sample-variance error of one $k$ bin is`.
- l.1353: `is, however, limited by` → `is limited by`.
- l.1357: `this multi-tracer lightcone pipeline provides a realistic platform` → `such multi-tracer lightcone modeling would provide a realistic platform`.
- l.933: `This difference comes from the non-linear clustering of the matter.` → `This difference most likely comes from the non-linear clustering of the matter.`
- l.1386: `The 21\,cm signal uses the $640^3$ grids.` → `The 21\,cm maps and statistics use the $640^3$ grids.`
- l.1577 and l.1579: "bracketing snapshots", "first snapshot" and "the snapshot nearest" → "renders". The paper keeps "full snapshots" for the particle outputs.
- l.1517: `which omits the local density.` → `which omits the local density and has a lower coefficient.`
- l.1380 caption: `$i \in \{\mathrm{H\,I},\ \mathrm{He\,II}\}$` → `$i \in \{{\rm H}, {\rm He}\}$`, as in the text.
- l.653: `the growing ionized component and the neutral emission peak contribute about equally to the asymmetry of the distribution.` → `the growing ionized component partly offsets the asymmetry of the neutral emission peak.`
- Spelling: "light cone" (l.396, l.488) against "lightcone" elsewhere. Pick one.
- l.1520 (optional): the ³He⁺–⁴He⁺ isotope shift computes to 13.4 km/s. Keep "14" only if McQuinn & Switzer print 14.
- l.1651 against l.1685: the AGN escape-fraction formula and "0.195 at z = 8.9" appear twice with different citations. Optionally replace the first with a pointer to Appendix~\ref{sec:others}.

## Part 3. Decisions for you (not text errors)

**D1. The 640³ 21 cm accuracy at z ≳ 9 is never stated.**
- The paper quotes 21 cm values at z = 9.2–10: the VID start, the power above z ≈ 9.5, the SKA crossing at 9.6 and BC 0.47 at 10.
- CLAUDE.md gives grid/cell mean ratios of 1.011 (z = 8), 1.033 (8.9) and 1.146 (10). The cause is the mass-weighted pixel temperature.
- Suggested addition after l.262 `…which are available at every render output.`:
  `Each pixel carries the mass-weighted mean temperature of its gas, which overestimates the effective temperature of the neutral gas while the heating is incomplete. The mean 21\,cm signal of the grid agrees with that of the gas cells to 1 per cent at $z = 8$ and 3 per cent at $z = 8.9$, and is 15 per cent higher at $z = 10$. Our 21\,cm results at $z \gtrsim 9$ are therefore approximate.`

**D2. The ³He abundance is not stated as a number.** The code uses [³He/H] = 10⁻⁵, and the text says "∼10⁻⁵". Optionally add `We adopt $[^3{\rm He}/{\rm H}] = 10^{-5}$.` to the 3.46 cm brightness paragraph.

**D3. Tests requested in August and never run.**
- Validating the sign flip on synthetic bubble fields. The text treats it as an effective scale.
- Repeating the He VID and bispectrum with density cuts or a halo mask. Only the spectra and r_p use cuts.
- Bootstrap errors on the VID moments.
- An independent reproduction by a collaborator.

## Part 4. Numbers checked on ORCD (read-only)

### Confirmed
These are computed with the notebooks' own conventions: 10 bins per decade, mode-weighted, log-log interpolation.

- **Helium VID** (`VID/He_cell/*_stats.csv`, histograms):
  - 68 per cent of voxels between 4×10⁻³ and 0.11 µK at z = 5;
  - medians 0.016 and 1.9×10⁻⁴ µK; maximum 25 µK;
  - P(>3 µK) up by 1.98 to z = 3.5 (1.90 to 3.37), and by 1.38 across 4.75 → 4.5;
  - σ 0.25 / 0.30 / 0.39; σ/mean 2.8 → 6.5;
  - skewness 14.7 and 16.5; kurtosis 335 and 410;
  - BC 0.53 / 0.64 / 0.70, crossing 5/9 at z ≈ 5.3;
  - all z = 6 values (σ 0.25, skewness 11.0, kurtosis 228, BC 0.53);
  - σ +19 and −19 per cent at the two steps; mean 0.059 → 0.047.
- **Hydrogen VID:**
  - every voxel is positive in all 47 maps at z = 5.75–9.25 (minimum 1.9×10⁻⁶ mK);
  - at z = 5, 1019 voxels lie above 300 mK and carry 0.73 of the fourth moment;
  - x̄ = 0.967 at z = 5.56.
- **Helium power spectrum** (`cell_test_ps`):
  - 4.0×10⁻⁴ (k = 0.1) and 9.9×10⁻³ (k = 1) at z = 5;
  - 3.19×10⁻⁴ at z = 4;
  - −30 per cent at k = 0.1 from z = 5 to 3.37;
  - k = 0.5 between 3.94 and 5.26×10⁻³;
  - 8.30 → 3.96×10⁻⁴ from z = 6 to 5;
  - 2.64×10⁻⁴ at z = 3.5;
  - restart +23 and +26 per cent; self-shielding −31 per cent;
  - 2.63×10⁻⁴ and 2.62×10⁻³ at z = 3.
- **Appendix D:**
  - b_rel at k = 1 is 2.62–2.84 ("2.6–2.8" holds) and 1.69–2.00 at k = 0.1;
  - x_HeIII 0.83 by mass and 0.93 by volume at z = 3.37;
  - |r_p| of the null maps ≤ 0.505 at k = 0.1.
- **Ionization history:** x̄_HeIII 0.0019 at z = 8 and 0.018 at z = 6.
- **Appendix B:**
  - He J ratio 4.05 and 0.062 at z = 5;
  - H +0.21 to +0.28 per cent (Z = 10⁻⁵); −4.88 / −2.07 per cent at z = 10 / 8; below 1 per cent from z ≈ 6.3;
  - spread 3.25 per cent at z = 8.9;
  - He +6.17 per cent at z = 4.25; −1.39 per cent at z = 4.75; +1.69 / −0.63 per cent at z = 5.5.
- **l.218:** 1+δ = 1000 at z = 4.75 is n_H = 0.036 cm⁻³, so "≳ 0.04" is a fair rounding.

### Checked in the second pass (details in JALPHA_NOTES §9)
- **Confirmed.**
  - The 17 and 19 per cent in Appendix D.
  - The THESAN-1 comparison: 75 per cent, 35 per cent, 5–45 per cent, 1.5–3, a factor of two at k = 5, about 0.6 for the pixel window, and the mode errors.
  - The bispectrum 1.3–2.8 (l.926), and −5.5 and −3.2 (l.933).
  - S_α^He > 0.95 with the He II coefficient (≥ 0.951 for non-star-forming gas at T ≥ 3×10³ K).
- **Needs a text fix:** the trough sentences at l.974 and l.1060 hold only for the brightness fields. See items 33 and 34.
- **Wording:** "emission peak (z ≈ 8.9)" is the highest of three gas-cell points. See item 35.
- **Also confirmed:** l.1635, 19 per cent of the young mass and 57 per cent of the He-band photons (0.188 and 0.566, from the logged BPASS yields and the `Z_snapshots.csv` weights).

**33. l.974.**
- Old: `Its minimum lies between the sampled configurations at $\cos\theta = -0.5$ (vertical dashed line) and $\cos\theta = -0.31$ at all redshifts.`
- New: `For $\delta T_\mathrm{b}^\mathrm{H}$, its minimum lies between the sampled configurations at $\cos\theta = -0.5$ (vertical dashed line) and $\cos\theta = -0.31$ at all redshifts. For $x_\mathrm{H\,I}$, the lowest sampled value is at $\cos\theta = -0.31$.`

**34. l.1060.**
- Old: `Its minimum lies between the sampled configurations at $\cos\theta = -0.5$ and $-0.31$ at all redshifts.`
- New: `Its minimum lies between the sampled configurations at $\cos\theta = -0.5$ and 0 at all redshifts. For $\delta T_\mathrm{b}^\mathrm{He}$ it lies between $-0.5$ and $-0.31$.`

**35. Appendix B.**
- Old: `At the emission peak ($z \approx 8.9$), the full metallicity range spans 3.2 per cent of the signal.`
- New: `Near the emission peak ($z \approx 8.9$), the full metallicity range spans 3.2 per cent of the signal.`
