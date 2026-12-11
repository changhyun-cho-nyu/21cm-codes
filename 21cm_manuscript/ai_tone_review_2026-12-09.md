# Passages that read as AI-written (2026-12-09)

Scanned the active text of `oja_template.tex` (comments and `comment` blocks removed). The abstract and the appendices are clean. The introduction carries most of it; Results, Discussion and Conclusion have it mainly in section openings and closing sentences.

Paragraphs are identified by section and opening words (line numbers drift). Rewrites keep every fact and citation of the original unless a note says otherwise. Nothing was changed in the tex.

## What makes it sound generated

1. **Evaluative words with no content.** In the active text: complementary ×14, systematically ×9, essential ×9, bridge ×6, state-of-the-art ×3, powerful ×3, uniquely ×3, critical ×2, robust ×3, plus crucial, unmatched, key challenge, Ultimately, Collectively, Notably, interplay.
2. **Sentences ending in an "-ing" clause** that interprets the fact ("…, reflecting the expansion…", "…, providing a unified view…", "…, indicating that…"): 31 in the main text.
3. **"Together / Collectively … complementary … more complete picture" closers** that restate the paragraph.
4. **The same explanation repeated in several sections.**
   - Faint 3.46 cm signal from the low ³He abundance plus weak coupling: Introduction ("However, detecting…"), Section 3.2 ("Figure … shows the spatial evolution… The most striking feature…") and Section 4.1 ("The 3.46 cm hyperfine transition… offers…").
   - Larger He III regions from rare quasars and long mean free paths: Section 3.3 (He PS panel a), Section 3.5 ("For comparable global ionized fractions…") and Section 4.2 ("The requirement for a large volume…").
   - Motivation of the VID and bispectrum: Introduction, then again at the start of Sections 3.2 and 3.4.
5. **Parallel template paragraphs.** The H and He power-spectrum panel (a) paragraphs have the same sentence frame. The H and He non-isosceles bispectrum openings do too.

## Priority 1: Introduction

### I1. First paragraph ("The onset of Cosmic Dawn…")
Words to fix: "marks a critical phase transition", "establishing a large-scale coupling between galaxy formation and the IGM" (repeats "couple to the IGM" from the sentence before), "making the completion redshift…", "provides a uniquely sensitive window into the interplay…, making it a primary target".

Replace the first two sentences and the last two:
```latex
The onset of Cosmic Dawn and the subsequent Epoch of Reionization (EoR) mark the period in which radiation from the first galaxies begins to couple to the intergalactic medium (IGM). During this period, ionizing photons from early sources change the thermal and ionization state of nearly every baryon \citep[see][for reviews]{Furlanetto2006, Pritchard2012, Mesinger2019}.
```
```latex
Reionization completes when enough photons have been delivered to ionize the last remaining neutral islands, near $z \sim 5.3$--$5.7$ \citep{Bosman2022, Zhu2022}. The completion redshift is therefore an integrated measure of the ionizing efficiency of galaxies and of the spatial distribution of sources and sinks. The EoR depends on both the early sources and the growth of cosmological structure, and it is the main target of 21\,cm observations.
```

### I2. "The 21 cm line of neutral hydrogen…" and "One of the major advantages…"
The two paragraphs make the same point twice (galaxy surveys sample "only the dense peaks" / "only the brightest peaks"; "a powerful probe" / "a powerful window").

Last two sentences of the first paragraph, replace with:
```latex
Together with the cosmological abundance of hydrogen, this low excitation threshold lets the 21\,cm line trace neutral hydrogen throughout the IGM, including low-density regions without luminous sources.
```
Second paragraph:
```latex
The 21\,cm line also gives a three-dimensional view of the IGM. Cosmological redshifting maps the emitted frequency to an observed frequency, $\nu_\mathrm{obs} = \nu_0/(1+z)$, so the frequency gives the line-of-sight distance. This allows tomographic maps of the IGM across cosmic history. The CMB gives only a projected two-dimensional map, and high-redshift galaxy surveys sample only the brightest peaks of the density field.
```

### I3. "Other hyperfine lines of light elements…", last two sentences
"As a result" does not follow from the weak coupling stated just before. "Together, the two lines offer a more complete picture…" restates the paragraph. Replace with:
```latex
The 3.46\,cm line therefore adds information on the timing, sources, and thermal state of the later stages of reionization.
```

### I4. "The observable quantity of interest…", last sentence
```latex
Both signals therefore depend on the timing and morphology of reionization. Different physical processes can produce similar signals, which motivates the use of several statistics.
```

### I5. "However, detecting the 21 cm and 3.46 cm signals…"
Cut ", making it a uniquely challenging target" so the sentence ends at `\citep{McQuinn2009}.`

### I6. "Current radio interferometers…", last two sentences
```latex
Together with instrumental noise and foreground subtraction, this makes direct tomographic imaging of the high-redshift IGM very difficult with current facilities. These instruments are pathfinders for the Square Kilometre Array \citep[SKA;][]{Koopmans2015, Chapman2015}, which will have the sensitivity to constrain the thermal and ionization state of the IGM.
```

### I7. The statistics paragraphs ("As a result, the majority…", "To address this limitation…", "Finally, to simultaneously capture…")
This is the most generated-sounding block: "utilized", "systematically quantifies", "inherently discards", "bridges the gap between spatial variance and topological asymmetry", "Collectively… complementary… more complete and robust characterization".

Second and third paragraphs, replace with:
```latex
One-point statistics \citep[e.g.,][]{Wyithe2007, Harker2009, Patil2014, Watkinson2014, Shimabukuro2015, Kittiwisit2016, Ross2017} such as the voxel intensity distribution \citep[VID; e.g.,][]{Breysse2017, Sabla2024} address this limitation. Summary statistics of the full probability density function, such as the variance and skewness, measure the asymmetry of the signal in real space. The VID, however, discards the information on spatial scales.

The bispectrum \citep[a three-point statistic; e.g.,][]{Bharadwaj2005, Lewis2011, Yoshiura2015, Watkinson2017, Majumdar2018, Watkinson2019, Hutter2020a, Acharya2024} keeps both the scale information and the non-Gaussian shape of the field. It measures the coupling between Fourier modes in triangle configurations. Used together, the one-, two- and three-point statistics constrain the morphology of the ionized regions and the reionization history better than any one of them alone.
```
In the first paragraph, "is the primary tool employed to characterize" can become "is the main statistic used to describe".

### I8. "Interpreting and reproducing…", last two sentences
```latex
Approaches that couple galaxy formation prescriptions with approximate radiative transfer, such as \textsc{meraxes} \citep[][]{Mutch2016}, \textsc{astraeus} \citep[][]{Hutter2020, Hutter2021}, \textsc{rsage} \citep[][]{Seiler2019}, and \textsc{polar} \citep[][]{Ma_2023,Acharya_2025, Ma_2026}, add more physics at a low computational cost. These approaches are used for parameter inference and large-scale statistical studies, but their approximations do not capture the fully nonlinear radiation--hydrodynamic (RHD) coupling.
```

### I9. "At intermediate levels of physical fidelity…"
The last sentence ("As a result, they occupy an intermediate regime…") repeats the first. Delete it.

### I10. "Ultimately, fully coupled large-volume RHD simulations…"
Also a content problem: it calls these simulations "large-volume", then says they are limited to $L \lesssim 100$ cMpc.
```latex
Fully coupled RHD simulations, such as \textsc{licorice} \citep[][]{Semelin2007, Semelin2017, Baek2009}, \textsc{croc} \citep[][]{Gnedin2014a, Gnedin2014b, Kaurov2016}, \textsc{CoDa} \citep[][]{Ocvirk2016, Ocvirk2020}, and \textsc{thesan} \citep[][]{Kannan2022, Garaldi2022, Garaldi2024, Smith2022}, evolve the gas dynamics, radiation, and galaxy formation together and give the most self-consistent models of the EoR. They follow the nonlinear coupling between star formation, feedback, and ionizing radiation, and have been used to study both galaxy evolution and the resulting 21\,cm signal \citep[e.g.,][]{Qin2022, Chen2026}. Their computational cost has so far restricted them to volumes of typically $L \lesssim 100$\,cMpc. Such volumes resolve individual galaxies and the local ionization structure, but they may not sample rare, high-mass halos or the largest ionized regions that dominate the large-scale 21\,cm signal \citep[][]{Iliev2014}. This matters most for the low-$k$ modes targeted by current and upcoming experiments such as SKA and HERA.
```
(The last sentence of the original, "Consequently, although RHD simulations offer unmatched physical fidelity, … key challenge…", is dropped: it restates the two before it.)

### I11. "In this work, we present the results from the LUMINA project…", first two sentences
"designed to bridge the gap", "state-of-the-art galaxy formation physics", "enabling a simultaneous treatment".
```latex
In this work, we present results from the \lumina project, a large-volume RHD simulation that follows both galaxy formation and the large-scale evolution of the IGM. \lumina combines a large cosmological volume ($L \approx 500\,\mathrm{cMpc}$, about 125 times the volume of typical $\sim 100\,\mathrm{cMpc}$ RHD simulations) with self-consistent radiative transfer and the \textsc{IllustrisTNG} galaxy formation model, including X-ray heating from high-mass X-ray binaries, AGN, and the hot interstellar medium (ISM). It follows hydrogen and helium reionization together.
```

### I12. "Leveraging this combination…", first sentence
```latex
We compute the VID, power spectrum, and bispectrum of the 21\,cm and 3.46\,cm signals. The large volume reduces the cosmic variance and samples the large-scale clustering of the ionized regions targeted by current and upcoming observations.
```

## Priority 2: Methods

| Where | Now | Suggested |
|---|---|---|
| 2.1, "LUMINA is a flagship RHD simulation…" | "significantly exceeds other state-of-the-art RHD suites with comparable physics" | "is larger than other RHD simulations with comparable physics" |
| same paragraph | "It is also essential for investigating large ionized regions" | "It also samples the large ionized regions" |
| 2.1, "For modeling processes occurring on scales smaller…" | "we employ the state-of-the-art IllustrisTNG galaxy formation model" | "we use the IllustrisTNG galaxy formation model" (keep the new citations) |
| 2.3, "To facilitate forward-modeling…" | "To facilitate forward-modeling of current and upcoming observations, LUMINA produces a diverse array of data products" | "\lumina writes several data products for forward modeling of observations \citep{Zier2026}." |
| same paragraph | "Additionally, the simulation generates high-cadence Cartesian renders" | "It also writes frequent Cartesian renders" |

## Priority 3: Results

### R1. Lightcone, "Figure … presents a multi-field lightcone…", last sentence
"…, providing a unified view of the coupled ionization history of the IGM." → `All four fields come from the on-the-fly lightcone of the simulation.`

### R2. Lightcone, "The x_HII sector shows…", last sentence
```latex
Hydrogen reionization is essentially complete by $z \approx 5.2$, but the helium sectors keep evolving down to $z = 3$. This second reionization cannot be observed with the 21\,cm line.
```

### R3. VID opening ("During the cosmic Dark Ages…" and "Despite its theoretical utility…")
**You chose to skip trims of the VID opening on 2026-12-02.** Flagged only because it repeats the introduction almost word for word ("essential…", "inherently insensitive…", "serves as a complementary one-point statistical tool", "Despite its theoretical utility", "Consequently, robust measurement…"). If you revisit it, a minimal version:
```latex
While two-point statistics such as the power spectrum quantify scale-dependent fluctuations, they do not measure the distribution of brightness temperatures. The VID, the probability distribution function (PDF) of the voxel intensities, measures it directly.
```
```latex
The VID is sensitive to cosmic variance in its non-Gaussian tails. In a small volume, a few large ionized regions can distort the PDF. Measuring the higher-order VID moments therefore requires a large volume.
```

### R4. He maps, "Figure … shows the spatial evolution of the 3.46 cm…"
"The most striking feature is the amplitude of the helium signal." → `The helium signal is very faint.`
"Together, they represent the primary observational challenge for detecting…" → `They make the 3.46\,cm line hard to detect with current and future radio interferometers.`

### R5. "At high redshifts (z ≳ 6)…"
"simultaneously supplying the He II ions and the free electrons" → "supplying both the He II ions and the free electrons".
"Conversely, the surrounding neutral IGM lacks both species and consequently appears at the lowest color level" → "The surrounding neutral IGM has neither and appears at the lowest color level".

### R6. Power spectrum panel (a), hydrogen ("Panel (a) traces the evolution of the ionization topology…")
```latex
Panel (a) shows the power spectrum of the ionized fraction. At early times ($z \sim 9$--$10$), the power is weak and peaks at high wavenumbers ($k \gtrsim 1\,h\,\mathrm{cMpc}^{-1}$), because the ionized regions are still small and isolated around the first galaxies. As reionization proceeds, the amplitude of $\Delta^2_{x_\mathrm{H\,II}}$ increases and the peak moves to lower $k$ as the \ion{H}{2} regions grow and merge.
```
(Rest of the paragraph unchanged.)

### R7. Power spectrum panel (a), helium ("Panel (a) traces the spatial fluctuations of the He III fraction…")
Same frame as R6, plus "revealing", "indicating", "systematically shifts", "reflecting", "larger coherent ionized structures".
```latex
Panel (a) shows the power spectrum of the \ion{He}{3} fraction. At early times ($z \approx 5$, $\bar{x}_\mathrm{He\,III} = 0.1$), it already peaks at $k \approx 0.3\,h\,\mathrm{cMpc}^{-1}$, from isolated \ion{He}{3} regions around the first luminous quasars. As helium reionization proceeds, the amplitude increases and the peak moves to lower $k$ as the \ion{He}{3} regions grow and merge, as for hydrogen. The power is largest near the midpoint of helium reionization and then falls rapidly as the \ion{He}{3} field becomes uniform by $z \approx 3.4$. In Section~\ref{sec:bubble}, we compare these peak scales with the \ion{He}{3} bubble size distribution. The scales are larger than for hydrogen, consistent with the rare, highly clustered quasars and the long mean free paths of their hard photons.
```

### R8. THESAN-1 comparison ("Comparing LUMINA with THESAN-1 reveals…")
First sentence → `The difference between \lumina and \textsc{thesan-1} depends on scale.`
"indicating that the bulk ionization morphology is consistent between the models" → "so the bulk ionization morphology is similar in the two models".
Last sentence → `\lumina is designed for the large-scale modes ($k \lesssim 0.1\,h\,\mathrm{cMpc}^{-1}$) targeted by SKA-Low and LOFAR, and \textsc{thesan-1} resolves the smallest scales better.`

### R9. Observational limits ("We compare our predicted 21 cm power spectra…"), last sentence
```latex
The three experiments cover different scales. LOFAR constrains the largest ($k \approx 0.07$--$0.4\,h\,\mathrm{cMpc}^{-1}$), MWA intermediate scales ($k \approx 0.14$--$0.35\,h\,\mathrm{cMpc}^{-1}$), and HERA smaller scales ($k \approx 0.4$--$2\,h\,\mathrm{cMpc}^{-1}$).
```

### R10. Bispectrum opening ("The bispectrum, which measures correlations…"), last two sentences
```latex
It is therefore sensitive to the sizes, shapes, and spatial distribution of the ionized regions. It measures non-Gaussian information that the power spectrum does not contain.
```

### R11. Isosceles item ("Isosceles configuration: By fixing k1 = k2…")
"this family probes mode coupling across scales spanning characteristic bubble growth. It systematically traces three reionization regimes." → "this family probes mode coupling on the scales of bubble growth. It follows three stages of reionization."

### R12. Non-isosceles, hydrogen ("Moving beyond isosceles configurations…")
```latex
We also compute a non-isosceles bispectrum with $k_1 = k_2/2 = 0.6\,h\,\mathrm{cMpc}^{-1}$. Its fixed legs correspond to $r_1 \approx 5.2\,h^{-1}\,\mathrm{cMpc}$ and $r_2 \approx 2.6\,h^{-1}\,\mathrm{cMpc}$, the scales of intermediate bubble growth and of the late fragmentation of the neutral islands.
```
Last sentence → `Because $k_1 \neq k_2$, this configuration has neither an equilateral nor a squeezed limit.` (drops "providing complementary morphological information…").

### R13. Non-isosceles, hydrogen comparison ("Comparing the x_HI and δT_b non-isosceles bispectra highlights…")
First sentence → `The $x_\mathrm{H\,I}$ and $\delta T_\mathrm{b}^\mathrm{H}$ non-isosceles bispectra differ because of the density and thermal structure.`
Last two sentences → `The $x_\mathrm{H\,I}$ field isolates the ionization topology, whereas $\delta T_\mathrm{b}^\mathrm{H}$ also depends on the matter clustering and the gas temperature.`

### R14. Non-isosceles, helium ("To probe cross-scale mode coupling during helium reionization…")
"Retaining the same asymmetric triangle geometry … bridges the characteristic scales" is not grammatical in meaning (a geometry does not bridge scales).
```latex
For helium, we use the same triangle shape at half the wavenumbers, $k_1 = k_2/2 = 0.3\,h\,\mathrm{cMpc}^{-1}$. Its legs correspond to the intermediate growth of the \ion{He}{3} regions ($r_1 \approx 10\,h^{-1}\,\mathrm{cMpc}$) and the late fragmentation of the \ion{He}{2} islands ($r_2 \approx 5\,h^{-1}\,\mathrm{cMpc}$). The same shape lets us compare the cross-scale coupling of stellar-driven hydrogen reionization and quasar-driven helium reionization.
```

### R15. Bubble sizes opening ("The characteristic size and topology…", "Traditional geometric methods…", "To bridge this gap…")
```latex
The sizes of the ionized regions depend on the clustering of the sources, on radiative feedback, and on the inside-out progression of reionization. The \ion{H}{2} region sizes reflect the stellar sources, and the \ion{He}{3} region sizes reflect the clustering and spectral hardness of quasars.
```
Last sentence of the second paragraph ("This fundamental disconnect…") → `This motivates methods that measure the bubble sizes from Fourier-space statistics.`
Third paragraph, first sentence ("To bridge this gap, we pursue…") → `We use two such estimates.`; its last sentence "reported in cMpc to facilitate direct comparison with MFP estimates" → "given in cMpc, as the MFP sizes".

### R16. Bubble sizes, panel (a) ("Figure … (a) presents the redshift evolution…")
Cut ", illustrating the broad range of ionized structures coexisting at each epoch".
"The persistent offset between the mean and median demonstrates that a small number of large, merged ionized regions dominate the bubble size distribution, pulling the mean systematically above the median until…" → "A few large, merged ionized regions pull the mean above the median until $\bar{x}_\mathrm{H\,II} \approx 0.95$."
"Overlaid are independent bubble scale estimates…, enabling direct comparison between real-space and Fourier-space estimators." → "The purple circles and green diamonds show the sizes from the power spectrum peak and from the bispectrum sign flip."

## Priority 4: Discussion and Conclusion

### D1. "The 3.46 cm hyperfine transition of ³He⁺ offers a complementary but intrinsically fainter probe. Its faintness has two compounding causes."
→ `The 3.46\,cm line of $^3{\rm He}^+$ is much fainter. Two effects combine.` (This is the third explanation of the faintness; Section 3.2 already gives it. You could shorten this one to a back-reference.)

### D2. "For their signal model, Spina2025…"
"Cross-correlation presents a powerful complementary strategy by suppressing uncorrelated foregrounds and instrumental noise." → `Cross-correlation with another tracer suppresses the uncorrelated foregrounds and instrumental noise.`

### D3. Box size ("A critical consideration in 21 cm cosmology…", "This apparent discrepancy…", "The requirement for a large volume…")
First sentence → `The simulation volume needed to sample the large-scale 21\,cm statistics is still debated.` (then "Previous studies have reported differing requirements." can go).
Second paragraph:
```latex
The studies differ because box size and resolution control different physics. High resolution resolves the Lyman-limit systems (LLSs) and dense filaments that absorb ionizing photons. These set the local mean free path and limit the growth of small bubbles. Resolution cannot replace volume, however. Only a large box reduces the cosmic variance, samples the long-wavelength density modes, and contains the rare, highly biased sources that make the reionization history depend on the environment.
```
(Drops "Consequently, while high resolution sets the local absorber-regulated boundary scales…", which restates the paragraph.)
Third paragraph, last sentence → `The 500\,cMpc volume of \lumina is therefore needed to sample helium reionization.`

### D4. Sub-volume VIDs ("As shown in Figure … (a), the full 500 cMpc domain…")
"yields a smooth, well-sampled statistical distribution" → "gives a smooth distribution"; "scatter substantially" → "scatter strongly".

### D5. Milestones ("The evolution of the 21 cm signal is often described…"), last sentence
"…, reflecting the coupled and inhomogeneous nature of early structure formation." → "…, because early structure formation is inhomogeneous."

### C1. Conclusion, "The hydrogen 21 cm results during reionization are our most robust predictions."
→ "our most reliable predictions".

### C2. Conclusion, "The results emphasized here…"
"for which the 500 cMpc volume of LUMINA is essential" → "which need the 500 cMpc volume of \lumina".
Last sentence:
```latex
This physics may be captured by smaller simulations with multi-frequency transport and self-consistent energy partition, the full speed of light \citep[e.g.,][]{Gnedin2026}, and a spin temperature computed during the run, together with the higher resolution \citep[][]{Kannan2025} and Population III modeling \citep[e.g.,][]{Saha2026} needed to converge the early star formation rate.
```

### C3. Conclusion, "Future work could…", last sentence
"Together with the joint tracking of hydrogen and helium reionization presented here, such multi-tracer lightcone modeling would provide a realistic platform for constraining early star formation and black hole growth." → `Such lightcone models of several tracers, combined with the joint view of hydrogen and helium reionization presented here, could constrain early star formation and black hole growth.`
"comprehensive instrument forward-modeling" → "a full instrument forward model".
