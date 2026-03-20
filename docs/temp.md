3. 修改dataconfig和policy key
在src/openpi/training/config 修改input output key
1. 首先请检查数据的action是什么格式，是否为absolute位置，还是relative位置,是 end tcp pose还是 joint pose
2. 如果为delta。extra_delta_transform: bool = Fasle， 如果是绝对位置，extra_delta_transform: bool = True
3. 如果是joint 和 tcp有分别的转化方式，还要注意rotation的表示方式
        # joint pose
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )
        # tcp pose
        if self.extra_delta_transform:
            data_transforms = data_transforms.push(
            inputs=[_transforms.DeltaTCPPoseActions(pos_dims=3, rotation_repr="axis_angle")],
            outputs=[_transforms.AbsoluteTCPPoseActions(pos_dims=3, rotation_repr="axis_angle")],
        )
4. 联合src/openpi/policies 调整key name，新建一个policy，例如 flexiv_policy_muti_image.py， input和config对齐，output是action dim，例如单臂是7，双臂是14
# 左边是数据里的格式observation/global， 右边是policy 里面的格式
_transforms.RepackTransform(
    {
       "observation/global": "images.global",
       "observation/left_wrist": "images.left_wrist",
       "observation/right_wrist": "images.right_wrist",
        "observation/state": "state",
        "actions": "actions",
        "prompt": "prompt",
    }
import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model



def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class FlexivMutiImageInputs(transforms.DataTransformFn):
    """
    This class is used to convert inputs to the model to the expected format. It is used for both training and inference.

    For your own dataset, you can copy this class and modify the keys based on the comments below to pipe
    the correct elements of your dataset into the model.
    """

    # Determines which model will be used.
    # Do not change this for your own dataset.
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        # Possibly need to parse images to uint8 (H,W,C) since LeRobot automatically
        # stores as float32 (C,H,W), gets skipped for policy inference.
        # Keep this for your own dataset, but if your dataset stores the images
        # in a different key than "observation/image" or "observation/wrist_image",
        # you should change it below.
        # Pi0 models support three image inputs at the moment: one third-person view,
        # and two wrist views (left and right). If your dataset does not have a particular type
        # of image, e.g. wrist images, you can comment it out here and replace it with zeros like we do for the
        # right wrist image below.
        global_image = _parse_image(data["observation/global"])
        left_wrist_image = _parse_image(data["observation/left_wrist"])
        right_wrist_image = _parse_image(data["observation/right_wrist"])
  
        # Create inputs dict. Do not change the keys in the dict below.
        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": global_image,
                "left_wrist_0_rgb": left_wrist_image,
                # Pad any non-existent images with zero-arrays of the appropriate shape.
                "right_wrist_0_rgb": right_wrist_image,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                # We only mask padding images for pi0 model, not pi0-FAST. Do not change this for your own dataset.
                "right_wrist_0_rgb": np.True_,
            },
        }

        # Pad actions to the model action dimension. Keep this for your own dataset.
        # Actions are only available during training.
        if "actions" in data:
            # inputs["actions"] = data["actions"]
            if data["actions"].shape[-1] == 7:
                # Convert to numpy array first, then pad from 7 to 32 dimensions with zeros
                actions_np = np.asarray(data["actions"])
                inputs["actions"] = actions_np

        # Pass the prompt (aka language instruction) to the model.
        # Keep this for your own dataset (but modify the key if the instruction is not
        # stored in "prompt"; the output dict always needs to have the key "prompt").
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class FlexivMutiImageOutputs(transforms.DataTransformFn):
    """
    This class is used to convert outputs from the model back the the dataset specific format. It is
    used for inference only.

    For your own dataset, you can copy this class and modify the action dimension based on the comments below.
    """

    def __call__(self, data: dict) -> dict:
        # Only return the first N actions -- since we padded actions above to fit the model action
        # dimension, we need to now parse out the correct number of actions in the return dict.
        # For Libero, we only return the first 7 actions (since the rest is padding).
        # For your own dataset, replace `7` with the action dimension of your dataset.
        return {"actions": np.asarray(data["actions"][:, :7])}

#在src/openpi/training/config 修改input output key
@dataclasses.dataclass(frozen=True)
class FlexivMutiImageDataConfig(DataConfigFactory):
    """
    This config is used to configure transforms that are applied at various parts of the data pipeline.
    For your own dataset, you can copy this class and modify the transforms to match your dataset based on the
    comments below.
    """

    extra_delta_transform: bool = True

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
    
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                       "observation/global": "images.global",
                       "observation/left_wrist": "images.left_wrist",
                       "observation/right_wrist": "images.right_wrist",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = _transforms.Group(
            inputs=[flexiv_policy_muti_image.FlexivMutiImageInputs(model_type=model_config.model_type)],
            outputs=[flexiv_policy_muti_image.FlexivMutiImageOutputs()],
        )

        if self.extra_delta_transform:
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaTCPPoseActions(pos_dims=3, rotation_repr="axis_angle")],
                outputs=[_transforms.AbsoluteTCPPoseActions(pos_dims=3, rotation_repr="axis_angle")],
            )

        model_transforms = ModelTransformFactory()(model_config)

        # We return all data transforms for training and inference. No need to change anything here.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


4. 写config
#如果想要修改pretrain_model path
#修改weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
#gs://openpi-assets/checkpoints/pi05_base/params ->/data/mingyu/model/openpi/openpi-assets/checkpoints/pi05_base/params
# 这里可以是任何训练过的ckpt

# Full Finetune
    TrainConfig(
        name="pi05_flexiv_dual_arm",
        checkpoint_base_dir="/data/mingyu/logs/pi05",
        exp_name="flexiv_dual_shoe_task_step1",
        model=pi0_config.Pi0Config(pi05=True),
        data=FlexivDualArmDataConfig(
            repo_id="magikonki/shoe_task_step1",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=4000,
            peak_lr=2e-5,
            decay_steps=50_000,
            decay_lr=5e-7,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=50_000,
        batch_size=16,
        num_workers=8,
        save_interval=1000,
        fsdp_devices=4,
        keep_period=10000,
    ),
    
   # LoRA
   TrainConfig(
    name="pi05_flexiv_dual_arm",
    checkpoint_base_dir="/data/mingyu/logs/pi05",
    exp_name="flexiv_dual_shoe_task_step1",
    model=pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    ),
    data=FlexivDualArmDataConfig(
        repo_id="magikonki/shoe_task_step1",
        base_config=DataConfig(prompt_from_task=True),
        extra_delta_transform=True,
    ),
    lr_schedule=_optimizer.CosineDecaySchedule(
        warmup_steps=4000,
        peak_lr=2e-5,
        decay_steps=50_000,
        decay_lr=5e-7,
    ),
    optimizer=_optimizer.AdamW(clip_gradient_norm=1),
    ema_decay=None,  # LoRA 时关 EMA
    weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
    num_train_steps=50_000,
    batch_size=16,
    num_workers=8,
    save_interval=1000,
    fsdp_devices=4,
    keep_period=10000,
    freeze_filter=pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    ).get_freeze_filter(),
),

• 这一步的核心不是“随便改几个 key”，而是把你的数据格式，完整接到 OpenPI 现有训练管线里。真正要做的事可以拆成 4 件：

  整体思路
  训练时数据会经过三层：

  1. 数据集原始字段
     比如 observation/...、action、prompt
  2. repack_transforms
     只负责“改名字、改嵌套结构”，不改数值语义。定义在 config.py
  3. data_transforms
     负责真正的数据语义变换，比如：

  - 图像从 CHW/float 转成 HWC/uint8
  - state/action 映射成模型要求的格式
  - absolute action 和 delta action 互转
    对应的模板在 libero_policy.py 和 aloha_policy.py

  你这段教程其实是在说：先确认你自己的数据语义，再照着 Libero/Aloha 各拷一套模板改成你的版本。

  第 1 步：先搞清你的 action 到底是什么
  这一步最重要，没判断清楚，后面训练会全错。

  你要先确认 3 个问题：

  - action 是 absolute 还是 delta
  - action 表示的是 joint pose 还是 TCP/end-effector pose
  - rotation 用什么表示
    常见有 axis-angle、euler、quat、6d rotation

  判断标准：

  - absolute
    每一帧 action 直接表示目标位姿/目标关节值
    例如“机械臂目标 joint angle”或“目标 TCP pose”
  - delta
    每一帧 action 表示相对当前状态的增量
    例如“下一步 TCP 平移 + 旋转增量”

  教程里这句要这么理解：

  - 如果你的数据本来就是 delta，extra_delta_transform = False
  - 如果你的数据本来是 absolute，而模型预训练时学的是 delta，就设 extra_delta_transform = True

  原因是这些 transform 的作用是“进模型前转成 delta，出模型后再转回 absolute”。
  这在 config.py:332 的 Libero 模板里写得很清楚。

  第 2 步：在 training config 里写你的 DataConfig
  这个文件负责“训练数据怎么进模型”。你要参考的是：

  - LeRobotLiberoDataConfig
    适合图像 + state + 末端动作这种风格
    见 config.py:282
  - LeRobotAlohaDataConfig
    适合 joint-based 动作，且有 gripper/joint 特殊变换
    见 config.py:229

  这一层你要改两部分：

  - RepackTransform
    把你数据集里的键名映射成 policy transform 想看到的键名
  - data_transforms
    决定输入/输出用哪个 policy transform，以及是否加 delta/absolute 互转

  你给的这段：

  _transforms.RepackTransform(
      {
         "observation/global": "images.global",
         "observation/left_wrist": "images.left_wrist",
         "observation/right_wrist": "images.right_wrist",
         "observation/state": "state",
         "actions": "actions",
         "prompt": "prompt",
      }
  )

  含义是：

  - 训练数据原始字段是右边这些
  - 经过 repack 后，后面的 policy transform 看到的是左边这些键

  这里最容易搞反。
  左边是“新结构里要生成的键”，右边是“原始数据里的旧路径”。这点可以看 transforms.py:80。

  第 3 步：在 policies 里写你自己的输入输出转换
  这一层负责把“通用 observation/action”变成模型真正吃的格式。

  你给的 FlexivMutiImageInputs/Outputs 做的事本质上是：

  - 从 observation/global、observation/left_wrist、observation/right_wrist 取图像
  - 统一整理成模型固定要求的 key：
      - image.base_0_rgb
      - image.left_wrist_0_rgb
      - image.right_wrist_0_rgb
      - image_mask
      - state
      - actions
      - prompt

  这里有两个关键点：

  - 模型内部图像 key 不要乱改
    参考 libero_policy.py:48 和 aloha_policy.py:47
  - Outputs 要把模型输出的 action 维度裁回你真实的数据维度
    单臂 7 维就取前 7
    双臂 14 维就取前 14

  所以你这里：

  return {"actions": np.asarray(data["actions"][:, :7])}

  如果是双臂，就必须改成 :14。

  另外，你的 Inputs 里这段：

  if data["actions"].shape[-1] == 7:
      inputs["actions"] = actions_np

  如果你的任务不止 7 维，这里就会漏掉 action。
  更合理的做法是直接按真实 action dim 处理，不要写死只接收 7 维。

  第 4 步：joint 和 TCP 要选对变换
  这部分是教程里最容易让人混淆的地方。

  如果你的 action 是 joint pose：

  - 参考 Aloha 风格
  - 用 _transforms.DeltaActions / AbsoluteActions
  - 一般还要用 mask 控制哪些维度做 delta，哪些维度保持 absolute
  - 典型例子是 gripper 常常保持 absolute，不跟关节一起做 delta
    见 config.py:260

  如果你的 action 是 TCP pose：

  - 用 _transforms.DeltaTCPPoseActions / AbsoluteTCPPoseActions
  - 必须明确 pos_dims 和 rotation_repr
  - 你示例里写的是 rotation_repr="axis_angle"，这要求你的数据旋转部分本来就是 axis-angle
    如果你数据是 quaternion 或 Euler，这里不能直接照抄

  所以这一步真正要问的是：
  “我数据里 action 的每一维，分别代表什么？”

  例如：

  - [x, y, z, rx, ry, rz, gripper] 且 rx,ry,rz 是 axis-angle
  - 或 [j1, j2, j3, j4, j5, j6, gripper]

  这两种要走完全不同的 transform。

  第 5 步：写训练配置 TrainConfig
  这一步才是把你刚才做好的 DataConfig 挂进训练入口。

  你这里主要改：

  - name
  - exp_name
  - checkpoint_base_dir
  - data=你的DataConfig(...)
  - weight_loader
  - batch_size、fsdp_devices、num_train_steps

  如果你要换预训练权重路径，就改：

  weight_loader=weight_loaders.CheckpointWeightLoader("你的ckpt路径")

  gs://... 可以换成本地路径，只要那个 checkpoint 结构兼容。

  Full finetune 和 LoRA 的区别主要是：

  - Full finetune
    训练全部参数
  - LoRA
    训练 LoRA adapter，通常还要加 freeze_filter=...get_freeze_filter()
    而且一般 ema_decay=None

  你现在真正应该按什么顺序做
  建议你按这个顺序，不要跳：

  1. 先把自己数据的 action 定义写清楚
     每一维含义、是不是 delta、是不是 joint、rotation 怎么表示
  2. 决定你是参考 Libero 模板还是 Aloha 模板
  3. 在 src/openpi/policies/ 新建你的 policy transform
     先把图像/state/action key 对齐
  4. 在 src/openpi/training/config.py 新建你的 DataConfig
  5. 只做一次最小验证
     用一条样本跑 through transforms，确认：
      - 图片 shape 对
      - state shape 对
      - action shape 对
      - 输出切片维度对
  6. 再写 TrainConfig

  你这段教程里最关键的一句，翻成人话就是
  “先判断你自己的动作语义，再决定需不需要把 absolute 转成 delta，然后把数据字段名和模型字段名对齐，最后把输出 action 维度裁回真实维度。”

  如果你愿意，我下一步可以直接帮你把这份教程改写成一份“面向 Flexiv 双臂数据集”的可执行清单，按文件逐项列出该改什么。












  总链路
  对这个项目来说，训练时一条样本大致按这条链路走：

  1. 选中一个 TrainConfig
  2. TrainConfig.data.create(...) 生成 DataConfig
  3. LeRobotDataset 或 DroidRldsDataset 读出原始样本字典
  4. 依次应用：
     repack_transforms.inputs
     -> data_transforms.inputs
     -> Normalize
     -> model_transforms.inputs
  5. 得到模型要求的字典结构
  6. 转成 Observation / Actions
  7. 送进模型训练

  推理时链路类似，但会多一条“输出反变换”链：

  1. 外部环境输入字典
  2. repack_transforms.inputs
  3. data_transforms.inputs
  4. Normalize
  5. model_transforms.inputs
  6. 模型采样出 actions
  7. model_transforms.outputs
  8. Unnormalize
  9. data_transforms.outputs
  10. repack_transforms.outputs

  从哪里开始
  训练入口在 scripts/train.py。
  它会调用 create_data_loader:223。

  配置定义在 src/openpi/training/config.py。

  你真正关心的三个 transform 层，也定义在这里的 DataConfig:65：

  - repack_transforms
  - data_transforms
  - model_transforms

  第 1 步：TrainConfig 变成 DataConfig
  每个训练配置里会挂一个 data=...，例如 LeRobotLiberoDataConfig(...)、LeRobotAlohaDataConfig(...)。
  这些类都在 src/openpi/training/config.py。

  它们的 create(...) 方法会产出最终 DataConfig，里面包含：

  - 数据集 repo_id
  - 归一化统计 norm_stats
  - repack_transforms
  - data_transforms
  - model_transforms
  - action_sequence_keys

  基础配置生成逻辑在 DataConfigFactory.create_base_config:179。

  这一步做的事：

  - 确定用哪个数据集
  - 加载 norm stats
  - 组装后面要执行的 transform 链

  第 2 步：数据集读出原始样本
  训练数据读取在 src/openpi/training/data_loader.py。

  LeRobot 数据集路径：

  - create_torch_dataset:130

  它会创建 LeRobotDataset(...)，并根据 action_sequence_keys 拼 action chunk。

  如果 prompt_from_task=True，还会先套一个 PromptFromLeRobotTask:310，从 task_index 生成 prompt。

  这一步输出的还是“原始数据样本字典”，还没变成模型格式。

  第 3 步：训练时真正执行的 transform 顺序
  训练 transform 顺序写死在 transform_dataset:172：

  [
      *data_config.repack_transforms.inputs,
      *data_config.data_transforms.inputs,
      Normalize(...),
      *data_config.model_transforms.inputs,
  ]

  也就是：

  1. repack
  2. robot/data-specific transform
  3. normalize
  4. model-specific transform

  这是你前面问的“为什么要分层”的直接证据。

  第 4 步：repack_transforms 做什么
  RepackTransform 定义在 src/openpi/transforms.py:80。

  它只做一件事：按你给的映射，把原始字典字段重新组织成新的字典结构。

  比如 Aloha 的默认 repack 在 LeRobotAlohaDataConfig:241：

  - observation.images.top -> images.cam_high
  - observation.state -> state
  - action -> actions

  Libero 的 repack 在 LeRobotLiberoDataConfig:290：

  - image -> observation/image
  - wrist_image -> observation/wrist_image
  - state -> observation/state
  - actions -> actions
  - prompt -> prompt

  注意这里它不改数值，只改“结构和字段名”。

  第 5 步：data_transforms 做什么
  这一层是“机器人/数据语义适配”。

  例子 1，Libero：
  在 LeRobotLiberoDataConfig.create:321 里：

  - 输入 transform: libero_policy.LiberoInputs(...)
  - 输出 transform: libero_policy.LiberoOutputs()

  具体逻辑在 src/openpi/policies/libero_policy.py：

  - _parse_image 把图像转成 uint8 HWC
  - LiberoInputs.__call__
      - 读取 observation/image
      - 读取 observation/wrist_image
      - 组装成模型内部要求的
          - image.base_0_rgb
          - image.left_wrist_0_rgb
          - image.right_wrist_0_rgb
          - image_mask
          - state
          - actions
          - prompt
  - LiberoOutputs.__call__
      - 从模型输出 actions 里只截前 7 维返回

  例子 2，Aloha：
  在 LeRobotAlohaDataConfig.create:259 里：

  - 输入 transform: aloha_policy.AlohaInputs(...)
  - 输出 transform: aloha_policy.AlohaOutputs(...)

  具体逻辑在 src/openpi/policies/aloha_policy.py：

  - _decode_aloha
      - state 解码
      - 图像从 CHW 转 HWC
  - _decode_state
      - 可选 joint flip
      - 可选 gripper 空间转换
  - AlohaInputs.__call__
      - 把相机名映射到模型要求的固定 key
      - 缺失相机用黑图补
      - 设置 image_mask
      - 训练时把 action 做 _encode_actions_inv
  - AlohaOutputs.__call__
      - 从模型输出取前 14 维
      - 再做 _encode_actions

  这层就是你要自己新增 flexiv_policy_multi_image.py 的地方。

  第 6 步：delta/absolute 转换在哪里
  joint 风格的 delta 转换在 src/openpi/transforms.py:204 和 src/openpi/transforms.py:226：

  - DeltaActions
  - AbsoluteActions

  逻辑很直接：

  - DeltaActions: actions -= state
  - AbsoluteActions: actions += state

  但只对 mask 指定的维度生效。
  mask 生成函数在 make_bool_mask:433。

  例如 Aloha 用的：

  make_bool_mask(6, -1, 6, -1)

  表示：

  - 前 6 维左臂 joint 做 delta
  - 第 7 维 gripper 不做
  - 接着 6 维右臂 joint 做 delta
  - 最后一维 gripper 不做

  Libero 的额外 delta 逻辑在 config.py:340。

  重要一点：
  你前面贴的 DeltaTCPPoseActions / AbsoluteTCPPoseActions，当前这个仓库里并不存在。我全仓库搜过，这份代码没有这两个类。也就是说，那段更像你手头外部教程或另一版代码，不是当前仓库现成实
  现。

  第 7 步：Normalize 做什么
  归一化在 Normalize:111。

  它会对有 norm stats 的键做标准化，通常是：

  - state
  - actions

  训练时是在 data_transforms 之后、model_transforms 之前做。
  推理时会在输出侧走对应的 Unnormalize:142，把动作从归一化空间还原回实际数值空间。

  第 8 步：model_transforms 做什么
  这一层是“最终变成模型真的能吃的格式”。
  工厂在 ModelTransformFactory:99。

  对 PI0/PI05，输入侧通常做：

  - InjectDefaultPrompt
  - ResizeImages(224, 224)
  - TokenizePrompt
  - PadStatesAndActions(action_dim)

  这些实现分别在：

  - InjectDefaultPrompt:95
  - ResizeImages:181
  - TokenizePrompt:248
  - PadStatesAndActions:326

  具体作用：

  - 没 prompt 就补默认 prompt
  - 图像 resize 到 224x224
  - prompt 文本变 token
  - state/actions pad 到模型 action_dim

  这一步之后，字典已经很接近模型结构了。

  第 9 步：字典变成 Observation / Actions
  模型结构定义在 src/openpi/models/model.py。

  关键是 Observation.from_dict:99。
  它要求输入字典里至少有：

  - image
  - image_mask
  - state

  可选有：

  - tokenized_prompt
  - tokenized_prompt_mask
  - FAST 用的 token mask

  它还会把 uint8 图像转成 [-1, 1] float32。

  这就是“模型真正输入结构”的最终定义。

  第 10 步：推理为什么也是同一套链
  推理配置组装在 src/openpi/policies/policy_config.py。

  create_trained_policy(...) 里，输入 transform 顺序是：

  *repack_transforms.inputs
  InjectDefaultPrompt
  *data_config.data_transforms.inputs
  Normalize
  *data_config.model_transforms.inputs

  输出 transform 顺序是：

  *data_config.model_transforms.outputs
  Unnormalize
  *data_config.data_transforms.outputs
  *repack_transforms.outputs

  真正执行在 src/openpi/policies/policy.py:58 的 Policy.infer(...)。

  所以训练和推理共享的是：

  - 同一份 data_transforms
  - 同一份 model_transforms
  - 同一套 normalization 语义

  这就是它要拆那么多层的原因。

  你当前要改的地方，对应到链路里是
  如果你做自己的 Flexiv 数据：

  1. 在 src/openpi/policies/ 新增一个 policy transform 文件
     负责“统一字段名 -> 模型内部结构”
  2. 在 src/openpi/training/config.py 新增一个 DataConfigFactory
     负责定义：
      - 原始数据字段 -> 统一字段名的 RepackTransform
      - 你的 data_transforms
      - 是否额外 delta 转换
  3. 在同文件新增一个 TrainConfig

  如果你要，我下一步可以直接把你这条链路，按你自己的 FlexivMutiImageDataConfig 示例，画成一张“输入字典每个 key 在每一步怎么变化”的对照表。
















  这段 LeRobotLiberoDataConfig 的作用，可以一句话概括为：

  它定义了“Libero 数据在训练/推理里，应该如何一步步变成模型能吃的格式”。

  它不是模型本身，也不是数据集本身，而是“数据适配规则”。

  我按结构给你拆开讲。

  1. 这个类是什么

  @dataclasses.dataclass(frozen=True)
  class LeRobotLiberoDataConfig(DataConfigFactory):

  含义是：

  - 它是一个 dataclass，配置对象
  - frozen=True 表示创建后不可修改
  - 它继承 DataConfigFactory
  - 它的职责不是直接存最终配置，而是“生成最终 DataConfig”

  也就是说，这个类更像一个“配置工厂”。

  你在 TrainConfig 里写：

  data=LeRobotLiberoDataConfig(...)

  真正训练时，会调用它的：

  create(...)

  生成一个完整的 DataConfig，然后 dataloader 再用这个 DataConfig 去处理样本。

  2. 这个字段是什么意思

  extra_delta_transform: bool = False

  这个布尔值控制：要不要再额外加一层 absolute -> delta 的动作转换。

  为什么会有这个选项？

  因为：

  - pi0/pi05 这类模型通常更习惯学习 delta action
  - 但不同数据集保存的 action 可能不一样
  - Libero 原始数据本来就是 delta
  - 所以正常情况下不需要再转一次，默认 False

  如果你有某些旧 checkpoint 或者特殊数据格式需要额外变换，就设成 True。

  3. create(...) 是干什么的

  def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:

  这是这个类最核心的函数。

  它会根据：

  - assets_dirs
  - model_config

  构造出完整的 DataConfig。

  这个函数内部一共干了 4 件事：

  1. 定义 repack_transform
  2. 定义 data_transforms
  3. 可选追加 delta transform
  4. 定义 model_transforms
  5. 把这些合并进最终 DataConfig

  下面逐段解释。

  ———

  4. 第一段：repack_transform

  repack_transform = _transforms.Group(
      inputs=[
          _transforms.RepackTransform(
              {
                  "observation/image": "image",
                  "observation/wrist_image": "wrist_image",
                  "observation/state": "state",
                  "actions": "actions",
                  "prompt": "prompt",
              }
          )
      ]
  )

  这一层的作用：
  把“数据集里的字段名”改成“Libero 推理接口常用字段名”。

  这里最重要的是理解 RepackTransform 的映射方向：

  {
      "新字段名": "旧字段名"
  }

  也就是：

  - 从原始样本里取 image
  - 放到新字典的 observation/image
  - 从原始样本里取 wrist_image
  - 放到 observation/wrist_image
  - 从原始样本里取 state
  - 放到 observation/state

  结果就是，原始数据例如：

  {
      "image": ...,
      "wrist_image": ...,
      "state": ...,
      "actions": ...,
      "prompt": ...
  }

  会先变成：

  {
      "observation": {
          "image": ...,
          "wrist_image": ...,
          "state": ...,
      },
      "actions": ...,
      "prompt": ...
  }

  为什么要这么做？

  因为后面的 libero_policy.LiberoInputs 不是直接读 image，它读的是：

  - observation/image
  - observation/wrist_image
  - observation/state

  所以这一层只是给后续 transform 对齐 key。

  注意：

  - repack_transform 只在训练数据从数据集读出来时用
  - 推理时默认不走这层，除非你额外传了推理侧的 repack

  所以它本质是“训练数据字段名适配”。

  ———

  5. 第二段：data_transforms

  data_transforms = _transforms.Group(
      inputs=[libero_policy.LiberoInputs(model_type=model_config.model_type)],
      outputs=[libero_policy.LiberoOutputs()],
  )

  这一层是最关键的“语义变换层”。

  它不是简单改 key，而是把“Libero风格输入”变成“模型真正要的输入结构”。

  这里分成两部分：

  - inputs
  - outputs

  含义是：

  - inputs：训练时、推理时，输入模型前执行
  - outputs：推理时，模型输出后执行

  训练时只会走 inputs，不会走 outputs。

  LiberoInputs(...) 做什么？
  在 libero_policy.py 里，它会：

  1. 读取：
      - observation/image
      - observation/wrist_image
      - observation/state
      - 可选 actions
      - 可选 prompt
  2. 处理图像：
      - 如果是 float，转 uint8
      - 如果是 CHW，转 HWC
  3. 组装成模型要求的格式：

  {
      "state": ...,
      "image": {
          "base_0_rgb": ...,
          "left_wrist_0_rgb": ...,
          "right_wrist_0_rgb": zeros_like(...),
      },
      "image_mask": {
          "base_0_rgb": True,
          "left_wrist_0_rgb": True,
          "right_wrist_0_rgb": False 或 True,
      },
      "actions": ...,
      "prompt": ...,
  }

  这里你就能看出：

  - repack_transform 是把 key 改成 observation/...
  - LiberoInputs 才是把数据真正变成模型结构

  LiberoOutputs() 做什么？
  推理时模型会输出 pad 后的动作，比如 32 维。
  但 Libero 实际只需要前 7 维，所以：

  return {"actions": np.asarray(data["actions"][:, :7])}

  也就是把模型输出再裁回 Libero 任务的 action 维度。

  ———

  6. 第三段：可选 delta transform

  if self.extra_delta_transform:
      delta_action_mask = _transforms.make_bool_mask(6, -1)
      data_transforms = data_transforms.push(
          inputs=[_transforms.DeltaActions(delta_action_mask)],
          outputs=[_transforms.AbsoluteActions(delta_action_mask)],
      )

  这一段是“可选追加动作空间变换”。

  先解释 mask：

  make_bool_mask(6, -1)

  得到的是：

  (True, True, True, True, True, True, False)

  意思是：

  - 前 6 维参与 delta/absolute 转换
  - 最后 1 维不参与

  为什么？

  因为 Libero 常见 action 结构是：

  - 前 6 维：机械臂运动相关
  - 第 7 维：gripper

  通常 gripper 保持 absolute，不做 delta。

  DeltaActions 做什么？
  把 absolute action 变成相对当前 state 的 delta action：

  actions[..., :dims] -= state[..., :dims]

  但只对 mask 为 True 的那些维度做。

  AbsoluteActions 做什么？
  推理输出时反过来做：

  actions[..., :dims] += state[..., :dims]

  也就是把模型输出的 delta action 还原回 absolute action。

  为什么 push(...) 这样写？

  因为 Group.push() 的规则是：

  - inputs 追加到输入链尾部
  - outputs 插到输出链头部

  所以结果是：

  训练/推理输入链：

  1. LiberoInputs
  2. DeltaActions

  推理输出链：

  1. AbsoluteActions
  2. LiberoOutputs

  这样刚好成对。

  ———

  7. 第四段：model_transforms

  model_transforms = ModelTransformFactory()(model_config)

  这一层是“模型通用处理层”，和 Libero 本身关系不大。

  它根据 model_config.model_type 生成不同模型需要的标准变换。

  以 PI0/PI05 为例，通常会加：

  - InjectDefaultPrompt
  - ResizeImages(224, 224)
  - TokenizePrompt(...)
  - PadStatesAndActions(model_config.action_dim)

  也就是说，经过 data_transforms 之后，虽然已经像模型输入了，但还没完全到“最终可喂模型”的状态。
  这一层负责最后补齐：

  - 图像尺寸统一
  - prompt 变 token
  - state/action pad 到模型要求维度

  这层是模型共性的，不是数据集特有的。

  ———

  8. 第五段：返回最终 DataConfig

  return dataclasses.replace(
      self.create_base_config(assets_dirs, model_config),
      repack_transforms=repack_transform,
      data_transforms=data_transforms,
      model_transforms=model_transforms,
  )

  这里的逻辑是：

  1. 先调用 self.create_base_config(...)
     得到一个基础 DataConfig

  这个基础配置里面会带上：

  - repo_id
  - asset_id
  - norm_stats
  - use_quantile_norm

  2. 再用 dataclasses.replace(...)
     把其中的：

  - repack_transforms
  - data_transforms
  - model_transforms

  替换成当前这个 Libero 配置专用的值

  所以最终返回的是一个完整 DataConfig。

  ———

  9. 训练时它到底怎么生效
  这个 DataConfig 最后会被 data_loader.py 使用。

  训练时 transform 顺序是：

  [
      *data_config.repack_transforms.inputs,
      *data_config.data_transforms.inputs,
      Normalize(...),
      *data_config.model_transforms.inputs,
  ]

  所以对于 LeRobotLiberoDataConfig，正常情况下顺序是：

  1. RepackTransform
  2. LiberoInputs
  3. Normalize
  4. ResizeImages / TokenizePrompt / PadStatesAndActions / ...

  如果 extra_delta_transform=True，则变成：

  1. RepackTransform
  2. LiberoInputs
  3. DeltaActions
  4. Normalize
  5. ModelTransformFactory 产生的 transforms

  推理时输出链则会包含：

  1. model_transforms.outputs
  2. Unnormalize
  3. AbsoluteActions（如果开了 extra delta）
  4. LiberoOutputs

  ———

  10. 用一个具体例子看
  假设数据集里原始样本是：

  {
      "image": img1,
      "wrist_image": img2,
      "state": s,
      "actions": a,
      "prompt": "pick up the block"
  }

  经过 RepackTransform 后：

  {
      "observation": {
          "image": img1,
          "wrist_image": img2,
          "state": s,
      },
      "actions": a,
      "prompt": "pick up the block"
  }

  经过 LiberoInputs 后：

  {
      "state": s,
      "image": {
          "base_0_rgb": ...,
          "left_wrist_0_rgb": ...,
          "right_wrist_0_rgb": zeros,
      },
      "image_mask": {
          "base_0_rgb": True,
          "left_wrist_0_rgb": True,
          "right_wrist_0_rgb": False,
      },
      "actions": a,
      "prompt": "pick up the block"
  }

  如果 extra_delta_transform=True，再经过 DeltaActions：

  {
      ...,
      "actions": a - state部分
  }

  然后经过 Normalize、ResizeImages、TokenizePrompt、PadStatesAndActions，才最终变成模型真正拿去训练的输入。

  ———

  11. 这个 config 的本质
  这整个类可以理解成：

  - repack_transform
    解决“数据集字段名长什么样”
  - data_transforms
    解决“Libero任务语义怎么翻译成模型接口”
  - extra_delta_transform
    解决“动作是 absolute 还是 delta”
  - model_transforms
    解决“模型最后还需要哪些标准预处理”

  所以它本质上是一个“Libero 数据接入 OpenPI 模型”的完整适配器。

  如果你愿意，我下一步可以继续把这段 LeRobotLiberoDataConfig 和 libero_policy.LiberoInputs/Outputs 一起画成一张“输入 key 到输出 key”的流程表。















我现在知道了整体方案是

服务器端
1. 接收机器人消息
2. 推理
3. 将推理结果发给机器人


机器人端
1. 接收服务器端消息
2. 执行
3. 将当前状态发给服务器

具体每一步的技术方案是怎么样的？有哪些是已经有了的？有哪些是需要自己写的？需要我提供哪些资料？




请先阅读整个项目的上下文
我现在已经完成了pi0.5的训练，想将其部署到真机上，下面称真机为xrobot。本机作为服务器远程推理。xrobot和服务器在一个局域网内。
训练好的ckpt位于/data/checkpoints/finetuned/pi05/xrobot/pick_toy2/pi05_xrobot_pick_toy2/run013/49999
机器人端什么代码都没写，机器人卖家给了sdk文档，详见docs/xrobot_sdk_docs
请给出一版行动方案
