##导出的模型只能用于生产环境部署,不能用于训练

import torch
import torchvision
import ssl
import urllib.request

# 解决SSL证书验证问题
ssl._create_default_https_context = ssl._create_unverified_context

# 加载预训练模型 (使用新的weights参数替代已弃用的pretrained)
model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
model.eval()

# 示例输入
example_input = torch.rand(1, 3, 224, 224)

# 方法1: 通过追踪(tracing)导出     CV类一般用此导出方式。
traced_script = torch.jit.trace(model, example_input)
traced_script.save("resnet18_traced.pt")

# 方法2: 通过脚本(scripting)导出       NLP类一般用此导出方式
scripted_model = torch.jit.script(model)
scripted_model.save("resnet18_scripted.pt")