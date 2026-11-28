# Evidence underlying benchmark labels

## Training evidence

The cysteine-free training group included 67 peptides recorded as toxic for which the six-seed sequence model assigned an out-of-fold toxicity probability no greater than 0.10. All six alternative predictors also called 62 of these peptides non-toxic.

| Evidence category | All 67 records | All alternative predictors called non-toxic |
| --- | ---: | ---: |
| Different molecule tested | 22 | 21 |
| Unresolved or insufficient evidence | 37 | 35 |
| Direct evidence of host damage | 8 | 6 |

| Recorded label | Cysteine count | High-confidence discordance | Total |
| --- | --- | ---: | ---: |
| Toxic | 0 | 67 | 207 |
| Toxic | Greater than 0 | 21 | 1,611 |
| Non-toxic | At least 7 | 6 | 43 |
| Non-toxic | Below 7 | 26 | 4,526 |

For records labeled toxic, discordance is a calibrated sequence probability no greater than 0.10. For records labeled non-toxic, it is a probability of at least 0.90.

## Test set 1

Fragment annotations and conflicting labels across sources flagged 344 records. The evidence review identified six cases in which a source assay concerned a different molecule, 333 with unresolved or insufficient evidence, and five with direct evidence for a named assay endpoint. The benchmark comparisons retain the recorded labels. The [flagged-record results](../results/test1_flagged_error_rates.csv) and [exclusion calculation](../results/test1_flagged_exclusion.json) quantify the effect of record selection on evaluation.

## Experimental evidence for reporting assay conditions

The literature panel summarizes 23 concentration-matched terminal-form comparisons for 10 base sequences in six studies of human erythrocytes. See [Badosa et al.](https://doi.org/10.1016/j.peptides.2007.09.010), [Machida et al.](https://doi.org/10.1271/bbb.64.985), [Saikia et al.](https://doi.org/10.1038/srep42994), [Strandberg et al.](https://doi.org/10.1351/pac200779040717), [Chekmenev et al.](https://doi.org/10.1016/j.bbamem.2006.03.034), and [Cardon et al.](https://doi.org/10.1371/journal.pone.0205727).

| Factor | Primary evidence |
| --- | --- |
| Buffer composition | [Helmerhorst et al., Table 2](https://doi.org/10.1016/S0014-5793(99)00411-1) compared human erythrocyte hemolysis in two buffers at the same pH. The buffers differed in composition. |
| Ionic strength and ion species | [Portlock et al.](https://pubmed.ncbi.nlm.nih.gov/1702318/) compared erythrocyte hemolysis across ionic conditions. [Garrigues et al., Figure 8](https://doi.org/10.1038/s41598-017-15277-w) provide an example of low responses in both buffers. |
| Cells and incubation | [Sæbø et al., Figures 1, 3, and 4](https://doi.org/10.3390/ijms24032914) compared erythrocyte source and concentration and incubation time. |
| pH and temperature | [Parpart et al., Figures 1, 2, and 4](https://doi.org/10.1172/JCI101847) measured human erythrocyte osmotic fragility. |
| Serum stability | [Koehbach et al., Figure 4](https://doi.org/10.3390/microorganisms9061249) measured intact peptide in human serum. |
| Membrane composition | [Matsuzaki et al.](https://doi.org/10.1021/bi00010a034) measured peptide interactions with model membranes. |
| Host-cell cytotoxicity | [Nixon et al., Table 3](https://doi.org/10.1016/j.bcp.2021.114693) report HEK293 cytotoxicity and human erythrocyte hemolysis for the same peptides. |

Each quantitative record should link the tested molecular form, assay endpoint and conditions, original measurement, and source. The criterion used for any derived binary label should be documented.
