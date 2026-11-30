# Bagel-Robotics-1

Bagel-Robotics-1 is Bagel Labs’ open-weight world-action model for bimanual robot manipulation. It predicts movements for both arms and grippers from a task instruction, three camera views and the robot’s current state.

Bagel Labs trained the video expert on bimanual robot demonstrations. The released video expert has **12.47B parameters**, 23.95% fewer than the 16.4B initialization. The policy **debuted at No. 3 among standalone models on RoboDojo-Sim**.

The `bagel-robotics` package provides the Python implementation and command-line tools for data selection, model compression, training and evaluation.

## Install

```bash
python -m pip install bagel-robotics
bagel-robotics --help
```

The package requires Python 3.10 or newer. The documented model workflows use Linux and Python 3.10. The model weights and encoder assets are downloaded separately.

- [Inference and RoboDojo-Sim evaluation](https://github.com/bageldotcom/Bagel-Robotics-1/blob/main/docs/EVALUATION.md)
- [Training and reproduction](https://github.com/bageldotcom/Bagel-Robotics-1/blob/main/docs/REPRODUCE.md)
- [Model weights and model card](https://huggingface.co/bageldotcom/Bagel-Robotics-1)
- [Model release and robot demos](https://blog.bagel.com/p/bagel-robotics-1)

The [Bagel Labs Research License 1.0](https://github.com/bageldotcom/Bagel-Robotics-1/blob/main/LICENSE) covers Bagel Labs’ contributions to the package and checkpoint weights. Upstream components retain their own terms. See the [third-party notices](https://github.com/bageldotcom/Bagel-Robotics-1/blob/main/licenses/THIRD-PARTY-NOTICES.txt).
