# Training and evaluation: data_row_v2_1

See the maintained English [reproduction guide](../../../README.md) for data preparation, environment requirements, model settings, commands and reporting.

This directory defines SegFormer-B0, DeepLabv3+–ResNet-34 and Agri-PIDNet-S, each with seeds **42, 43 and 44**, on one locked split: **nine runs** in total.

The clean package excludes the environment, MMSegmentation installation, pretrained weights, dataset and historical split provenance. Configs and scripts retain `/home/pc/mmseg_AI` paths; extracting elsewhere does not automatically relocate the runtime or outputs. Read the guide's prerequisites before execution.

Use validation-selected checkpoints and report all three seeds. Never select a seed or checkpoint using test performance.

Dataset: [Zenodo DOI 10.5281/zenodo.25220132](https://doi.org/10.5281/zenodo.25220132).

Research article citation: **to be updated after publication**.
