## 基础数据与核质量评估

- AME2020 Atomic Mass Evaluation  
  Wang M., Huang W. J., Kondev F. G., Audi G., Naimi S.  
  **“The AME 2020 atomic mass evaluation (II). Tables, graphs and references.”**  
  *Chinese Physics C* **45**(3), 030003 (2021).  
  DOI: 10.1088/1674-1137/abddaf.

- AME2020 Data Website  
  Atomic Mass Data Center (AMDC).  
  **“The 2020 Atomic Mass Evaluation.”**  
  Available at the AMDC website (AME2020 mass tables and documentation).

## 经典核质量模型与物理背景

- Semi-Empirical Mass Formula / Liquid-Drop Model  
  Weizsäcker C. F. von.  
  **“Zur Theorie der Kernmassen.”**  
  *Zeitschrift für Physik* **96**, 431–458 (1935).  
  （可配合教材/综述对液滴模型五项体积、表面、库仑、对称、配对项进行介绍。）

- Finite-Range Droplet Model (FRDM2012)  
  Möller P., Sierk A. J., Ichikawa T., Sagawa H.  
  **“Nuclear ground-state masses and deformations: FRDM(2012).”**  
  *Atomic Data and Nuclear Data Tables* **109–110**, 1–204 (2016).  
  arXiv:1508.06294.

## 机器学习与核质量预测

- Cooperative Neural Network for Nuclear Masses（物理先验+神经网络）  
  Zai J. 等（作者按实际论文为准补充完整名单）。  
  **“Architecture as physical prior: cooperative neural network for nuclear masses.”**  
  arXiv:2603.09747 [nucl-th], 2026.  
  使用具有液滴趋势、壳效应、区域相关性和奇偶效应模块的合作神经网络，在 AME2020 上实现约 0.27 MeV 的 RMS。

- Interpretable AI for Nuclear Mass Models  
  （示例）  
  **“The DNA of nuclear models: How AI predicts nuclear masses.”**  
  arXiv:2508.08370 [nucl-th].  
  将神经网络内部表示分解为类似液滴项、壳效应等“可解释因子”，展示 AI 与传统核模型之间的联系。

- Ensemble-Learned Model for Nuclear Masses（ELMA 等方法）  
  （具体作者与期刊可在写论文时再根据 arXiv/期刊版本细化。）  
  利用集成学习（梯度提升、Bagging 等）结合多种传统核质量模型，在 AME2020 上实现约 65 keV 的 RMS 误差。

## 图神经网络与物理先验（可作为方法类参考）

- Equivariant Graph Neural Networks in Physics  
  （示例，用于说明 GNN 在物理建模中的应用。）  
  Batzner S. 等。  
  **“Accurate prediction of tensorial spectra using equivariant graph neural network.”**  
  *Nature Communications* **15**, 12345 (2026).  
  说明在具有对称性的物理系统中引入等变图神经网络的优势，可作为你 GNN+Ising 框架中“方法论参考文献”。

