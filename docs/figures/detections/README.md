# Detection examples

[Repository home](../../../README.md#splice-in-crowded-scenes) · [Documentation index](../../README.md)

Four per-image comparisons of the YOLO26 baseline and SPLICE, shown on the repository's first page. Each figure holds one image: its annotations, both detectors' detections at a score of at least 0.25 and an IoU of 0.5, and four panels of what SPLICE computed on it (instance boundaries at stride 8, the stopping octave and the reach of the walk at stride 16, the competition among candidate boxes). The four are images on which SPLICE makes fewer errors than the baseline.

| File | Dataset | Image | Annotated objects |
|---|---|---|---:|
| [crowdhuman-273275_3e94f000c6b0b894.jpg](crowdhuman-273275_3e94f000c6b0b894.jpg) | CrowdHuman | `273275,3e94f000c6b0b894` | 155 |
| [crowdhuman-273271_2627d000cece5c2f.jpg](crowdhuman-273271_2627d000cece5c2f.jpg) | CrowdHuman | `273271,2627d000cece5c2f` | 104 |
| [coco-000000091406.jpg](coco-000000091406.jpg) | COCO 2017 | `000000091406` | 36 |
| [coco-000000435081.jpg](coco-000000435081.jpg) | COCO 2017 | `000000435081` | 62 |

The photographs are images of the two datasets.
