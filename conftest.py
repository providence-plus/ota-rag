"""pytest 自动加载的根配置文件。

作用只有一个：保证 `import rag` 能成功。
pytest 会把 conftest.py 所在目录插到 sys.path 最前面，
所以只要这个文件存在，测试里就能直接 import 项目里的包。

C++ 类比：相当于给编译器加了一条 -I（include path）。
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
