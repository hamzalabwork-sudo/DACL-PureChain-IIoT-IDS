<p align="center">
  <img src="docs/project-icon.svg" alt="Drift-Aware Continual Learning for Industrial IoT Intrusion Detection" width="120">
</p>

<p align="center">
  <a href="docs/RESEARCH.md"><img src="https://img.shields.io/badge/Research-Guide-2463C5.svg" alt="Research Guide"></a>
  <a href="simulation/dacl/"><img src="https://img.shields.io/badge/Source-Code-0B806F.svg" alt="Source Code"></a>
  <a href="simulation/configs/"><img src="https://img.shields.io/badge/Study-Configs-7247B5.svg" alt="Study Configs"></a>
  <a href="simulation/results/"><img src="https://img.shields.io/badge/Study-Results-AC521E.svg" alt="Study Results"></a>
</p>

# Drift-Aware Continual Learning for Industrial IoT Intrusion Detection

> Hamza Ibrahim, Love Allen Chijioke Ahakonye, Jae-Min Lee and Dong-Seong Kim
>
> **DACL** adapts an intrusion detector when traffic changes, stops training when performance recovers and checks each candidate before it can serve traffic.
>
> - 📈 **Detect drift** by tracking errors, predictive uncertainty and shifts in input features.
> - 🧠 **Retain prior knowledge** by replaying examples from each class and selectively preserving the previous model's predictions.
> - 🗳️ **Verify updates** with a PureChain contract requiring approval from two of three validators.

## 📦 What's included

- [x] [Continual learning methods](simulation/dacl/) and [experiment configurations](simulation/configs/)
- [x] [ModelUpdateGate contract](simulation/chain/ModelUpdateGate.sol) and [ledger integration](simulation/chain/)
- [x] [Saved experiment results](simulation/results/) and [table generator](paper/make_tables.py)

[Full research guide](docs/RESEARCH.md)

## 🚀 Quick start

<details>
<summary>Clone the repository</summary>

```bash
git clone https://github.com/hamzalabwork-sudo/DACL-PureChain-IIoT-IDS.git
cd DACL-PureChain-IIoT-IDS
```

</details>

With Python 3.10 or newer, regenerate the paper's tables and figures from the saved results. Run from the repository root. This step needs neither a GPU nor a PureChain account.

```bash
python -m pip install -r requirements.txt
python paper/make_tables.py
```

## 📊 Explore the experiments

| Question | Where to look |
|---|---|
| How well does the detector adapt over its lifetime? | [Per-dataset reports](simulation/results/per_dataset/) covering detection, retention and six model architectures |
| How do scarce labels affect learning? | [Label availability experiments](simulation/results/labels_report/) with 1%, 5% and 10% labelled data |
| Which updates pass verification? | [Validator decisions and reports](simulation/results/gate3_report/) |
| How does verification scale? | [Live measurements](simulation/results/chain_scalability/) with 1, 5 and 10 gateways |

Most verification experiments use the local contract simulator. The live WUSTL-IIoT configuration and the multi-gateway benchmark use PureChain. To retrain the detectors, obtain the datasets separately and follow the paths in the corresponding configurations.

## 📝 Citation and license

The paper *Drift-Aware Continual Learning with PureChain-Verified Model Updates for Real-Time Industrial IoT Intrusion Detection* was submitted to the *IEEE Internet of Things Journal*. Use [CITATION.cff](CITATION.cff) to cite the paper. The code is available under the [MIT License](LICENSE).

## 📬 Contact

For questions about the study or its implementation, [open an issue](https://github.com/hamzalabwork-sudo/DACL-PureChain-IIoT-IDS/issues).
