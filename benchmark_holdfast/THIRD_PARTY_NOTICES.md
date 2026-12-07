# Third-Party Notices

HoldFast is released under the MIT License. Copyright (c) 2026 Alamgir Hossain. See [LICENSE](LICENSE).

This file lists the code, data and assets in this repository that come from other sources, with their
licenses and the attribution they require. It also lists the Python packages that HoldFast uses. Those
packages are installed separately and are not part of this repository.

## 1. Code adapted from other repositories

The files named below contain code adapted from the following repositories. Each of these repositories is
released under the MIT License, and its copyright notice and permission notice are reproduced in full.

### 1.1 Online-3D-BPP-PCT

- Repository: https://github.com/alexfrom0815/Online-3D-BPP-PCT, commit 5e7b4238b18310af4529e0f85157d17de605850c
- License: MIT License, Copyright (c) 2026 Hang Zhao
- Paper: Hang Zhao, Yang Yu and Kai Xu. Learning Efficient Online 3D Bin Packing on Packing Configuration
  Trees. International Conference on Learning Representations (ICLR), 2022.
- Files in HoldFast:
  - `holdfast/planners/learned/pct/model.py`: the PCT policy network, adapted from `attention_model.py`,
    `graph_encoder.py` and `model.py`.
  - `holdfast/training/kfac.py`: the K-FAC optimizer, adapted from `kfac.py`.
  - `holdfast/training/pct.py`: the actor-critic update with ACKTR, adapted from `train_tools.py`.

```
MIT License

Copyright (c) 2026 Hang Zhao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 1.2 pytorch-a2c-ppo-acktr-gail

- Repository: https://github.com/ikostrikov/pytorch-a2c-ppo-acktr-gail
- License: MIT License, Copyright (c) 2017 Ilya Kostrikov
- The K-FAC optimizer and the ACKTR update of the PCT code are based on this repository.
- Files in HoldFast:
  - `holdfast/training/kfac.py`: the K-FAC optimizer (`a2c_ppo_acktr/algo/kfac.py`).
  - `holdfast/training/pct.py`: the sampled Fisher loss of the ACKTR update (`a2c_ppo_acktr/algo/a2c_acktr.py`).
  - `holdfast/planners/learned/gopt/model.py`: the weight initialization helper `init` (`a2c_ppo_acktr/utils.py`).

```
MIT License

Copyright (c) 2017 Ilya Kostrikov

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 1.3 attention-learn-to-route

- Repository: https://github.com/wouterkool/attention-learn-to-route
- License: MIT License, Copyright (c) 2018 Wouter Kool
- Paper: Wouter Kool, Herke van Hoof and Max Welling. Attention, Learn to Solve Routing Problems!
  International Conference on Learning Representations (ICLR), 2019.
- The graph attention encoder of the PCT code is based on this repository. The PCT network in
  `holdfast/planners/learned/pct/model.py` follows its structure through the PCT code.

```
MIT License

Copyright (c) 2018 Wouter Kool

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 1.4 Machine-Learning-Collection

- Repository: https://github.com/aladdinpersson/Machine-Learning-Collection, file
  `ML/Pytorch/more_advanced/transformer_from_scratch/transformer_from_scratch.py`
- License: MIT License, Copyright (c) 2020 Aladdin Persson
- Files in HoldFast:
  - `holdfast/planners/learned/gopt/model.py`: the attention and transformer blocks.

```
MIT License

Copyright (c) 2020 Aladdin Persson

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. Methods implemented from publications

The planners below are written from the descriptions in the cited papers. They contain no code from the
authors of these papers, apart from the parts listed in Section 1.

| Method | Files in HoldFast | Reference |
|---|---|---|
| GOPT | `holdfast/planners/learned/gopt/`, `holdfast/training/gopt.py` | Heng Xiong, Changrong Guo, Jian Peng, Kai Ding, Wenjie Chen, Xuchong Qiu, Long Bai and Jianfeng Xu. GOPT: Generalizable Online 3D Bin Packing via Transformer-Based Deep Reinforcement Learning. IEEE Robotics and Automation Letters, 9(11):10335-10342, 2024. doi:10.1109/LRA.2024.3468161. The network in `holdfast/planners/learned/gopt/model.py` is written from the paper, with the attention and transformer blocks of Section 1.4 and the initialization helper of Section 1.2. The training settings follow the configuration published with the paper at https://github.com/Xiong5Heng/GOPT. The code of that repository is released by its authors for academic use only and is not included in HoldFast. |
| Hierarchical reinforcement learning planner | `holdfast/planners/learned/hierarchical_rl/`, `holdfast/training/hierarchical_rl.py` | Wang et al. Robotic Bin Packing via Hierarchical Reinforcement Learning. IEEE Transactions on Automation Science and Engineering, 23:8634-8646, 2026. The noisy linear layers follow Fortunato et al., Noisy Networks for Exploration, ICLR 2018. |
| PCT leaf expansion and Tree of Packing search | `holdfast/planners/learned/pct/env.py`, `holdfast/planners/learned/pct/policy.py` | Hang Zhao, Juzhan Xu, Kexiong Yu, Ruizhen Hu, Chenyang Zhu, Bo Du and Kai Xu. Deliberate Planning of 3D Bin Packing on Packing Configuration Trees. arXiv:2504.04421, 2025. |
| TSAW and ITSAW | `holdfast/planners/tsaw/tsaw.py` | Guoshuai Jiao, Min Huang, Yang Song, Haobin Li and Xingwei Wang. Container Loading Problem Based on Robotic Loader System: An Optimization Approach. Expert Systems with Applications, 236:121222, 2024. doi:10.1016/j.eswa.2023.121222. |

## 3. Data from published documents

The values below are numbers read from public documents. No figure, table or text of these documents is
reproduced in this repository. The values are approximate and are meant for simulation only. They must not
be used to operate, load or certify a real robot or aircraft. Use the original documents for that. The
publishers of these documents are not affiliated with HoldFast and do not endorse it.

### 3.1 UR30 payload chart

- File: `holdfast/robot/data/ur30_payload_chart.csv`
- Source: Universal Robots A/S. UR30 User Manual, software version 5.26, document 718-786-00, section 9.1
  Maximum Payload, figure on page 99.
- The rated payload against the offset of the center of gravity (full performance curve and expanded payload
  curve) was read from the figure. The read error is about 0.1 kg.

### 3.2 Robot arm parameters

- File: `holdfast/robot/specs.py`
- Sources:
  - Universal Robots A/S. DH parameters for calculations of kinematics and dynamics.
    https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/
  - Universal Robots A/S. UR30 data sheet and technical sheet.
    https://www.universal-robots.com/manuals/latest/en/datasheets/ur30/ and
    https://www.universal-robots.com/manuals/latest/en/techsheets/ur30/
  - Universal Robots A/S. UR20 data sheet. https://www.universal-robots.com/manuals/latest/en/datasheets/ur20/
  - Universal Robots A/S. Max. joint torques UR20/UR30.
    https://universal-robots.com/articles/ur/robot-care-maintenance/max-joint-torques-ur20
  - Universal Robots ROS 2 Description, `config/ur30/joint_limits.yaml`.
    https://github.com/UniversalRobots/Universal_Robots_ROS2_Description (BSD-3-Clause). Only joint limit
    values are used. No file from this repository is included.
- The robot model is built in code from simple shapes (cylinders, capsules and boxes) and the parameters
  above. No mesh, URDF or MJCF file from Universal Robots or any other source is included.

### 3.3 Cargo hold geometry

- File: `holdfast/hold/specs.py`
- Sources:
  - Airbus. A320 Aircraft Characteristics, Airport and Maintenance Planning.
    https://aircraft.airbus.com/sites/g/files/jlcbta126/files/2024-06/AC_A320_0624.pdf
  - Airbus. A321 Aircraft Characteristics, Airport and Maintenance Planning, Rev. Mar 01/22. Read from
    https://aviation.hawaii.gov/wp-content/uploads/2025/06/Airbus-techdata-AC_A321_0322-2.pdf
  - Airbus. A220-300 Airport Planning, Issue 031, 19 October 2023.
    https://aircraft.airbus.com/sites/g/files/jlcbta126/files/2023-11/A220-300APP-Issue031-00-19Oct2023.pdf
  - Airbus. A220 ACP, Issue 009, 24 April 2025.
    https://aircraft.airbus.com/sites/g/files/jlcbta126/files/2025-05/A220-ACP-Issue009-00-24Apr2025.PDF
  - Boeing Commercial Airplanes. 737 MAX Airplane Characteristics for Airport Planning, Rev. K.
    https://www.boeing.com/content/dam/boeing/v2/airports/acaps/737MAX_RevK.pdf
  - Boeing Commercial Airplanes. 737 Airplane Characteristics for Airport Planning (737NG), Rev. C.
    https://www.boeing.com/content/dam/boeing/v2/airports/acaps/737NG_REV_C.pdf
  - Etihad Airways. Cargo hold information.
    https://www.etihad.com/content/dam/eag/etihadairways/etihadcom/2025/pdf/medical/cargo-hold-information-36.pdf
  - Ural Airlines Cargo. Airbus A320. https://cargo.uralairlines.ru/en/planes/airbus-a320
  - JetBlue. Maximum Dimension Guide, A320 and A321.
    https://jetblue.com/magnoliaauthor/dam/ui-assets/p/Maximum_Dimension_Guide-A320-and-A321-5.pdf
  - Polar Air Cargo. 737-800BCF fact sheet.
    https://www.polaraircargo.com/wp-content/uploads/2019/04/737-800BCF_A4OneSheet_final.pdf
- Each value in the file is marked as taken from a source, read from a figure, or estimated.

### 3.4 Bag sizes, masses and friction

- File: `holdfast/bags/spec.py`
- Sources:
  - International Air Transport Association. Checked baggage. https://www.iata.org/en/programs/ops-infra/baggage/check-bag/
  - International Air Transport Association. Passenger baggage rules.
    https://www.iata.org/en/programs/ops-infra/baggage/passenger-baggage-rules/
  - American Airlines. Oversize and overweight bags.
    https://www.aa.com/i18n/travel-info/baggage/oversize-and-overweight-baggage.html
  - American Airlines. Specialty and sports items. https://www.aa.com/web/i18n/travel-info/baggage/specialty-and-sports.html
  - Iberia. Checked baggage allowance. https://www.iberia.com/luggage/allowance-in-hold/
  - ISO 12604-1:2017. Aircraft ground handling, Checked baggage, Part 1: Mass and dimensions (public preview).
    https://cdn.standards.iteh.ai/samples/66360/377e6c9d8dff47d69ee160319fd542c8/ISO-12604-1-2017.pdf
  - European Union Aviation Safety Agency. Weight survey of passengers and baggage, final report (2009).
    https://www.easa.europa.eu/sites/default/files/dfu/Weight%20Survey%20R20090095%20Final.pdf
  - European Union Aviation Safety Agency. Review of standard passenger weights (2022).
    https://www.easa.europa.eu/en/newsroom-and-events/news/easa-review-standard-passenger-weights-2022-shows-no-significant-change
  - UK Health and Safety Executive. Baggage handling report (2005). https://www.hse.gov.uk/airtransport/assets/docs/baggage.pdf
  - Product pages for suitcase, duffel, golf bag and carton sizes: Samsonite (https://samsonite.co.uk/large-suitcases),
    rollingluggage.com (Samsonite Essens size lists), The North Face (Base Camp Duffel XL and XXL),
    Decathlon (wheeled golf travel cover) and U-Haul (24 x 18 x 18 in box). The full URLs are listed in
    `SOURCES` in `holdfast/bags/spec.py`.
  - The Engineering ToolBox. Friction and friction coefficients.
    https://www.engineeringtoolbox.com/friction-coefficients-d_778.html
  - Wikipedia. Baggage allowance. https://en.wikipedia.org/wiki/Baggage_allowance
- Only sizes, masses and friction values are used. No product image, logo or text is included.

## 4. Assets made by code

- The bag meshes are generated by `holdfast/bags/meshes.py`, and the bag and hold textures by
  `holdfast/bags/textures.py` and `holdfast/hold/textures.py`. They are made from numbers and seeded noise
  by HoldFast code and are covered by the MIT License of HoldFast. The lettering on the bag labels uses a
  block font defined in the code.
- The placard textures are drawn with the default font of Pillow, Aileron Regular
  (https://dotcolon.net/fonts/aileron), which its publisher dedicates to the public domain under CC0 1.0. No
  font file is included in this repository.

## 5. Trademarks

Airbus, A220, A320 and A321 are trademarks of Airbus. Boeing and 737 are trademarks of The Boeing Company.
Universal Robots and UR30 are trademarks of Universal Robots A/S. Samsonite, The North Face, Decathlon and
U-Haul are trademarks of their owners. All other product and company names are trademarks of their owners.
They are used only to identify the sources of the data. Their use does not imply any affiliation with or
endorsement of HoldFast.

## 6. Python packages used by HoldFast

HoldFast imports the packages below. They are installed separately and are not part of this repository.
Their licenses apply to them as distributed by their projects.

| Package | Version tested | License | Project |
|---|---|---|---|
| Python | 3.11 | Python Software Foundation License 2.0 | https://www.python.org |
| NumPy | 2.4.6 | BSD-3-Clause | https://github.com/numpy/numpy |
| SciPy | 1.17.1 | BSD-3-Clause | https://github.com/scipy/scipy |
| MuJoCo | 4.0.1 | Apache-2.0 | https://github.com/google-deepmind/mujoco |
| PyTorch | 2.14.1 | BSD-3-Clause | https://github.com/pytorch/pytorch |
| Pillow | 13.0.0 | MIT-CMU | https://github.com/python-pillow/Pillow |
| trimesh | 5.2.2 | MIT | https://github.com/mikedh/trimesh |
| Matplotlib | 3.11.2 | Matplotlib License (based on the PSF license) | https://github.com/matplotlib/matplotlib |
| pytest (tests only) | 9.2.0 | MIT | https://github.com/pytest-dev/pytest |
