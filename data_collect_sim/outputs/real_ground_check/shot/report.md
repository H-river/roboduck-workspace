# real_ground_check：/home/jiamo/Microduck-build-tutorial-main/data_collect_sim/outputs/real_ground_check/self_test/shot.yaml

| 标记 | 实测位置 m | raw 像素 | 预测位置 m | 误差 cm | 修正后误差 cm |
|---|---|---|---|---|---|
| mk0 | [0.29936, 0.00751] | [990.7, 466.0] | [0.299, 0.008] | 0.0 | 0.0 |
| mk1 | [0.4993, 0.01247] | [758.5, 458.4] | [0.5, 0.012] | 0.1 | 0.0 |
| mk3 | [0.50675, -0.28743] | [759.9, 44.8] | [0.51, -0.285] | 0.4 | 0.3 |
| mk4 | [0.99915, 0.02488] | [579.4, 452.5] | [1.002, 0.025] | 0.3 | 0.0 |

让误差最小的相机安装修正：俯仰 +0.03°（正 = 更向下）、横滚 -0.00°、高度 -0.02 cm（相对 configs/robots/hd1910.yaml 的 head_camera 安装值；不自动写回）。

按这张图修正后的相机俯角 +17.35°（鸭子自己站着时拍的，即站立俯角），用 `scripts/choose_crop.py` 的同一规则（上沿在水平线上方 5°）算出 r0 = **338**（现在配置的是 344）。

未使用的标记：mk2（outside the camera view (nominal mount)）；mk5（outside the camera view (nominal mount)）
