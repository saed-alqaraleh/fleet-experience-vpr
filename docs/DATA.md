# Data provenance and rights

## Boreas

- Provider: Autonomous Space Robotics Lab (ASRL), University of Toronto.
- Dataset access: [AWS Registry of Open Data](https://registry.opendata.aws/boreas/).
- Dataset license: [CC BY 4.0](https://github.com/utiasASRL/pyboreas/blob/master/DATA_LICENSE.md), with attribution under the [license terms](https://creativecommons.org/licenses/by/4.0/).
- Citation: Burnett et al., *Boreas: A Multi-Season Autonomous Driving Dataset*, International Journal of Robotics Research.
- The study derives subsampled geographic frame sequences, match indices, matching costs, geographic errors, verification scores and evaluation metrics from Boreas. These are research-derived records, not a raw dataset mirror. Boreas coordinates retain provider attribution.

The Glen Shields reference is boreas-2021-04-08-12-44. The pool metadata and rank records identify the six-query selection and chronological replay. Industrial uses the sunny boreas-2024-12-05-14-12 anchor and night-snow traversals on 2024-12-23 at 17:01 and 17:18. The archived records retain original sequence identifiers and timestamps.

## IDD Multimodal

Access the official [India Driving Datasets portal](https://indiadrivingdata.org/) under the provider's registration and license requirements. This package includes numerical evaluation records, not IDD images, raw sensor archives, coordinate files or descriptors. No right to redistribute the registered dataset is asserted. Use provider-authorized copies for fresh evaluation.

## Models and software

Official pretrained encoders are used without task-specific fine-tuning. Obtain checkpoints from upstream providers and comply with their individual code, weight and training-data terms.

- [MixVPR](https://github.com/amaralibey/MixVPR)
- [MegaLoc](https://github.com/gmberton/MegaLoc)
- [Torchvision ResNet](https://pytorch.org/vision/stable/models/resnet.html)
- [scikit-image HOG](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.hog)

No pretrained weights are bundled. Descriptor arrays are not redistributed. The authors' research software rights are separate from third-party components; the root rights notice does not relicense upstream code or data. Original model-source licensing and checkpoint terms apply at the provider.

## Publication assets

Camera imagery and formatted manuscript figures are not distributed in this repository. The qualitative manifest records source frame identities and fingerprints for independently obtaining authorized data. The README plot is regenerated exclusively from archived numerical research records.

## Provenance

[SOURCE_PROVENANCE.csv](SOURCE_PROVENANCE.csv) records each preserved source artifact, its source archive member, byte size and SHA-256 digest. Original numerical records are retained without recomputation or modification. Independent verification and plotting are separate from archived source code.
