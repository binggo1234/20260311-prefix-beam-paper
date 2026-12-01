# 独立矩形构造入口

从项目根执行，不需要安装原生排样库或编译C++。

```sh
PYTHONPATH=src python -m inrp.independent_constructor request.json new_result.json --seconds 60
```

request.json沿用PackingRequest的名义尺寸字段，不需要导入handoff模块。

```json
{
  "case_id": "example",
  "board_width_mm": 2440,
  "board_height_mm": 1220,
  "trim_mm": 5,
  "tool_diameter_mm": 6,
  "allow_rotation": true,
  "geometry_semantics": "nominal_with_tool_clearance",
  "parts": [
    {
      "part_id": "A",
      "source_part_id": "source-A",
      "nominal_width_mm": 500,
      "nominal_height_mm": 300,
      "allowed_rotations_deg": [0, 90]
    }
  ]
}
```

只接受单一规格原板、无缺陷、无卸货约束。尺寸须有限且精确到0.01mm，part_id唯一。source_part_id是必须保留的源身份字段。全局旋转开关与逐件允许角度共同生效。输出路径已存在则拒绝覆盖。输入读取、完整构造、搜索、核验和输出使用同一预算，预留最多6秒且不超过总时限10%收尾。预算采用协作式检查，外部正式工人仍应设置进程超时。

输出含完整名义placements、full/feasible、boards、net_utilization_percent、elapsed_seconds和meta。输出名义坐标包含刀具半径偏移，板内边界和非重叠按刀具包络验证。meta区分初解数、初解板数、束搜索是否尝试/完成/中断、已完成部分的件数和节点展开；部分搜索不是完整候选。

Python接口也可直接使用整数模型，单位为0.01mm。

```python
from inrp.budget import TotalBudget
from inrp.independent_constructor import ConstructiveInstance, Item, solve, verify

instance = ConstructiveInstance(
    width=244000, height=122000, trim=500, tool=600,
    items=(Item("A", "source-A", width=50000, height=30000),),
)
budget = TotalBudget(total_s=60, closing_reserve_s=6)
result = solve(instance, budget, beam_width=8, branch_limit=8, node_limit=256)
verify(instance, result)
```

调用方可在读取原始输入前创建TotalBudget，随后将同一对象传入solve。新模块只依赖Python标准库和项目预算模块，不需要原有MCTS、前缀搜索、ORTools或第三方原生排样库才能运行。项目其他入口仍可能使用它们，本次没有修改项目整体依赖声明。

测试：`python -m pytest tests/test_independent_constructor.py -q`。该实现属于既有MaxRects/束搜索方法的独立实现，非已验证的新算法。[F15结果与限制](independent-constructor-20261201.md)
