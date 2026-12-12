# Python 复习笔记

Signal 项目里遇到的 Python 基础用法。后续遇到新的问题，继续补在这一份笔记里。

## 函数参数里的 `*`、`*args` 和 `**kwargs`

- 定义里的单独 `*` 表示后面的参数只能按名字传入。[`experiment.py`](../experiment.py) 中的调用写作 `run_experiment(propose, rank, get_candidate_key=key_fn)`。能否省略取决于有没有默认值。
- 定义里的 `*args` 把多余的位置参数收进元组，`**kwargs` 把多余的关键字参数收进字典。进入函数后可以直接使用这些容器。
- 调用里的 `*args` 和 `**kwargs` 把已经收集的参数展开，常用来原样转交给另一个函数。

```python
def show(*args, **kwargs):
    return args, kwargs.get("name", "匿名")

def forward(*args, **kwargs):
    return show(*args, **kwargs)

assert forward(10, 20, name="小明") == ((10, 20), "小明")
```

## `Callable`、`TypeVar` 和常见类型标注

- `Callable[[int], str]` 表示接收一个整数并返回字符串的可调用对象。项目里的 `collections.abc.Callable` 和常见的 `typing.Callable` 都能表达这种签名。
- `Candidate = TypeVar("Candidate")` 定义一个类型变量。同一个 `Candidate` 出现在 `propose` 的返回值和 `rank` 的输入里，供类型检查器检查两者能否接起来。`Generic[Candidate]` 则让类也能使用这个类型参数，例如 `ExperimentResult[str]`。
- `tuple[int, ...]` 表示任意长度的整数元组。`tuple[int, str]` 表示固定两个元素，类型依次为整数和字符串。
- `Optional[int]` 表示值可以是整数或 `None`。在函数签名里，`value: Optional[int] = None` 的默认值才让调用者可以省略 `value`。

这些类型标注主要供阅读和静态检查。Python 通常不会根据它们自动检查实参。

### `Generic` 给类声明类型参数

`ExperimentResult[Candidate]` 表示结果对象保留候选的具体类型。如果一次调用产生的是字符串候选，类型检查器可以把结果推断为 `ExperimentResult[str]`，并知道 `final_candidates` 的元素是字符串。这样既能提供准确的编辑器补全，也能在运行前发现把候选误当成其他类型的用法。

`Generic` 不参与候选排序或稳态判断，也不会在构造结果时自动检查元素类型。项目确定只使用一种正式候选类型后，可以用该类直接标注字段和函数签名。

## `@dataclass(frozen=True)`

`@dataclass` 根据标注过的字段生成构造方法、可读的对象表示以及按字段比较的相等判断。`frozen=True` 禁止给已有字段重新赋值。默认的相等比较配合 `frozen=True` 会生成哈希方法。[`candidate_key.py`](../candidate_key.py) 里的两个字段都可哈希，所以 `CandidateKey` 可以放进集合或作为字典键。

```python
from candidate_key import CandidateKey, SignalHead

first = CandidateKey("random_forest", SignalHead.RANGE)
another = CandidateKey("random_forest", SignalHead.RANGE)
assert first == another
assert len({first, another}) == 1
```

组合身份只由模型家族和输出头决定，因此阈值调整不会改变组合的 `CandidateKey`。`frozen=True` 冻结的是字段的赋值。若字段里放的是列表，列表本身仍然可变。

## `Enum` 与 `class SignalHead(str, Enum)`

`Enum` 定义一组固定选项。`SignalHead.RANGE.name` 是 `"RANGE"`，`.value` 是 `"range"`，`SignalHead("range")` 可以根据值找到成员。传入未定义的值会抛出 `ValueError`。

当前代码同时继承 `str` 和 `Enum`，所以成员本身也可以参与字符串比较。普通 `Enum` 也可以保存字符串值，需要字符串时显式取 `.value`。对混合继承的版本，混用成员和字符串做集合元素或字典键时，两者可能被当作同一个键。

```python
from candidate_key import SignalHead

assert SignalHead("range") is SignalHead.RANGE
assert SignalHead.RANGE.value == "range"
assert len({SignalHead.RANGE, "range"}) == 1
```

## 多继承遇到同名方法

`class C(A, B)` 继承两个父类。Python 按方法解析顺序（MRO）查找同名方法，使用找到的第一个定义。这个顺序可以通过 `C.__mro__` 查看。

```python
class A:
    def label(self):
        return "A"

class B:
    def label(self):
        return "B"

class C(A, B):
    pass

assert C().label() == "A"
assert C.__mro__ == (C, A, B, object)
```

把父类顺序换成 `C(B, A)`，这里就会先找到 `B.label`。`super()` 会沿当前实例类型的 MRO，从当前方法所属的类之后继续查找。若继承关系无法排出一致顺序，定义类时会抛出 `TypeError`。

## `src/` 和 `utils/` 的命名

这两个名字都是项目惯例。移动目录后，构建和导入路径由项目配置决定。

- `src/` 是 source 的缩写，常用来集中放应用或库的源码。Python 的一种布局是把包放在 `src/my_app/`，把测试放在根目录的 `tests/`。配置并安装该包后，用 `import my_app`。
- `utils.py` 或 `utils/` 用来放多个模块共用的小型辅助函数。具有明确职责的代码用职责命名更容易查找，例如交易日对齐可放在 `trading_calendar.py`。

## 从 Excel 行迭代器取表头并查列

在 [`market_data/prices.py`](../market_data/prices.py) 中，`sheet.iter_rows(min_row=2, max_row=2, values_only=True)` 创建一个逐行产出的迭代器。范围只包含 Excel 第 2 行，`values_only=True` 使每行产出一个单元格值的元组。[openpyxl 文档](https://openpyxl.readthedocs.io/en/stable/api/openpyxl.worksheet.worksheet.html#openpyxl.worksheet.worksheet.Worksheet.iter_rows)

`next(rows, ())` 取迭代器的下一项，也就是整行。迭代器已经耗尽时返回默认值 `()`。迭代器可以根据需要生成下一行，无须先建一张行列表。[Python 文档](https://docs.python.org/3/builtins/functions.html#next)

列表和元组都有 `.index(value)`。它返回从 0 开始的第一个匹配位置，缺值时抛出 `ValueError`。要找出全部同名列，可以用 `enumerate` 同时遍历下标和值。[Python 序列操作](https://docs.python.org/3/builtins/stdtypes.html#common-sequence-operations)

```python
header = ("日期", "加权价", "加权价")

assert header.index("加权价") == 1
assert [i for i, name in enumerate(header) if name == "加权价"] == [1, 2]
```

## `Mapping` 表示按键查询的接口

`collections.abc.Mapping` 描述字典一类对象的查询和遍历能力，例如 `prices[day]`、`prices.get(day)`、`prices.items()` 和 `len(prices)`。普通 `dict` 符合这个接口。

`Mapping[date, Optional[float]]` 表示键是日期，值是浮点数或 `None`。函数入参用 `Mapping`，意味着它只依赖查询接口。实际传入的 `dict` 仍然可以修改。需要在函数内增删或更新键值时，可以用 `MutableMapping` 表达这个要求。

`Mapping` 还有其他实现。`MappingProxyType(prices)` 给字典提供一个只读视图。`ChainMap(overrides, defaults)` 把多张表当作一张查，先查 `overrides`，缺键时接着查 `defaults`。

入参标注为 `Mapping` 时，这些对象和普通字典都可以直接传入。入参标注为 `dict` 时，表达的是具体接收字典。如果所有调用方都传字典，写 `dict` 也合理。

## 字典排序与浅拷贝

- `sorted(prices)` 遍历字典的键，返回排好序的键列表。原字典保留原来的遍历顺序。
- `dict(prices)` 创建一个新字典，保留原有的键值对应关系和遍历顺序。这是浅拷贝。给新字典的某个键重新赋值只改新字典。如果两份字典共享的值是列表，并且直接修改这个列表的内容，两边都能看到变化。

收益代码用 `trading_days` 按日期处理数据，用 `filled_prices` 保存插值结果。价格值是浮点数或 `None`，补值只需要给副本中的键重新赋值。

## 先写临时文件再替换输出

用 `"w"` 打开已有文件会立刻清空它。逐行生成 JSONL 时，如果写到一半出现异常，直接写目标路径会留下半份数据，原来的完整版本也已经被覆盖。

先在目标目录下创建临时目录，把内容写完并关闭临时文件，再调用 `temporary_path.replace(output_path)`。这样，写入失败时已有输出仍可用，成功时目标路径一次切换到新文件。临时目录放在目标目录下面，让两条路径位于同一文件系统，便于原子替换。`with TemporaryDirectory(...)` 在退出时清理临时目录。

## 从标准输入执行 Python 及其权限边界

- **文件创建权限。** `os.umask(0o077)` 设置进程的创建掩码。从请求的权限位扣去掩码后，常见的文件权限 `0o666` 变成 `0o600`，目录权限 `0o777` 变成 `0o700`。这一步管新建时的默认权限，实际结果还受请求权限和文件系统规则影响。[umask 手册](https://manpages.debian.org/testing/manpages-dev/umask.2.en.html#DESCRIPTION)
- **进程资源限制。** `setrlimit` 接收 `(软限制, 硬限制)`。软限制是当前执行的上限，硬限制约束软限制能调到多高。Linux 的 `RLIMIT_NPROC` 按真实用户 ID 统计已有线程，同一用户下其他程序的线程也计入。普通进程无法调高自己的硬限制，内核对特权进程有例外。[Python resource 文档](https://docs.python.org/3/library/resource.html#resource.setrlimit) · [Linux getrlimit 手册](https://man7.org/linux/man-pages/man2/getrlimit.2.html#DESCRIPTION)
- **读取、编译、执行。** `sys.stdin.buffer.read()` 读取到输入结束，得到 `bytes`。`compile(source, "<agent-python>", "exec")` 把语句编译成代码对象，虚拟文件名用于回溯定位。`exec(code, {"__name__": "__main__"})` 用这份字典作为执行时的全局和局部命名空间，Python 会补入内置对象。[Python compile 文档](https://docs.python.org/3/builtins/functions.html#compile) · [Python exec 文档](https://docs.python.org/3/builtins/functions.html#exec)

命名空间决定代码运行时能直接解析哪些名字。执行进程能访问哪些文件和网络，以及可用多少 CPU 和内存，取决于 Python 外层的权限、隔离和资源限制。判断整个执行环境能否承载不可信代码，要看这些限制实际在哪里施加。

## 待复习

- [ ] `openpyxl` 的用法
- [ ] `zipfile` 的用法
- [ ] `pathlib` 的用法
- [ ] `datetime` 的用法
