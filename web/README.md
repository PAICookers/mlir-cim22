# CIM22 本地编译验证工作台

## 启动工作台

先按 [Python 快速开始](../python/README.md#安装预编译-wheel)在应用工程中安装两个 wheel。要运行全部框架示例，在同一应用目录追加安装以下依赖。若使用 CPU 版 PyTorch，先从相同的源安装匹配的 torchvision：

```sh
uv add --index pytorch-cpu=https://download.pytorch.org/whl/cpu "torchvision>=0.29,<0.30"
```

将 wheel 文件名、DVS 模型包目录和示例目录替换为实际路径。示例脚本取自与 wheel 对应提交的 `python/examples/`。

```sh
uv add "./wheels/<cim22-wheel>.whl[web,tensorflow,jax]"
uv run cim22-web --model-dir "<DVS 模型包目录>" --examples-dir "<仓库目录>/python/examples"
```

打开[本地工作台](http://127.0.0.1:8000)，选择 PyTorch、TensorFlow 或 JAX 页面，使用默认的软件仿真运行示例。页面日志显示各组输入的对照结果和 CIM 调用次数。DVS 板卡执行与 MNIST 训练的详细操作见[工作台使用指南](../.agents/skills/cim22-user-guide/references/web.md)。

## DVS 选层

在 **DVS 应用** 确认模型权重、测试集目录和 USB 配置，勾选
**仅将选定叶子层部署到 CIM，其余层在 CPU 执行**，再从候选列表选择一层或多层。
依次点击 **导入模型与测试集**、**编译模型**，编译完成后即可运行样本。
取消选层模式可自动映射整图。两种模式的编译预热都需要连接 CIM22 板卡。

## 开发

前端开发工具需要 Node.js `^22.22.2 || ^24.15.0 || >=26`（CI 使用 Node.js 24），
并使用 `package.json` 声明的 pnpm 版本。维护者按
[源码构建说明](../docs/BUILDING.md) 准备依赖后，在 `web/` 执行：

```sh
pnpm install --frozen-lockfile
pnpm format:check
pnpm lint
pnpm build
pnpm test
```

使用 `pnpm format` 统一源码、测试和配置文件的排版；`pnpm format:check` 只检查。
Prettier 使用两空格缩进、双引号、分号和 LF 换行，按 80 列自动折行。
ESLint 检查 TypeScript、React Hooks 和配置文件，Stylelint 检查 CSS，并允许
Tailwind CSS 4 的 `@theme`。运行 `pnpm lint:fix` 自动修复可修复的问题，再执行
`pnpm format`。生成目录与锁文件不参与格式化。

前端依赖以 `pnpm-lock.yaml` 为准，安装与更新统一使用 pnpm。
构建结果写入 `python/cim22/web/static/`，Python 服务不需要常驻 Node.js。

### 分层执行的软件回归

依赖和原生工具链就绪后，在 `python/` 执行：

```sh
uv run --no-sync python -m pytest -q tests/test_layers.py tests/test_module_offload.py tests/test_web.py
```

测试覆盖 DVS 候选解析、Web 选层提交，以及通用后端的单层和多层编译。
模拟器回归检查实际 CIM 调用次数、产物、Host 保留及与 PyTorch 的输出对照。
