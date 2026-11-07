# Data

Nothing in this repository redistributes image data. Both collections are public and must be obtained from their sources.

## NIH ChestX-ray14
112,120 frontal chest radiographs, 30,805 patients, labels extracted from reports by NLP.

Strata used here:
- **positive** — *Pneumonia* present, irrespective of co-labels
- **negative-healthy** — *No Finding* and nothing else
- **negative-confounder** — *Effusion*, *Oedema* or *Atelectasis*, pneumonia absent
- **excluded** — every other label combination (27,876 images)

731 images carried pneumonia together with a confounder label (effusion 269, oedema 340, atelectasis 262) and were routed to positive. That is the conservative direction for a specificity claim: it keeps difficult positives rather than deleting them.

**Do not commit images.** They are not redistributable and the repository does not need them — `results/predictions.csv` carries paths and scores only.

## COVID-19 Radiography Database
10,192 Normal, 6,012 Lung_Opacity, 1,345 Viral_Pneumonia; 299×299 PNG; masks excluded from every count.

Warning for anyone comparing numbers across collections: the Normal and Viral_Pneumonia classes derive from the Kermany paediatric source and Lung_Opacity from RSNA, so this is not a homogeneous external cohort. That is why arms C3/C4 are reported as flag rates and within-collection AUROCs, never as external validation, and why the paper prints the untrained-network and site-probe controls next to them.

## May be committed
code, metrics, predictions (paths + scores + labels), figures, config constants

## Must not be committed
images, dataset archives, `kaggle.json`, API tokens, checkpoints over GitHub's size limit (use a release asset)
