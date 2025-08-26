# 增强版交换机流量模拟器

## 概述

这是一个增强版的交换机流量模拟器，在原有功能基础上增加了流量多样性和故障注入系统，用于测试和评估异常检测算法的效果。

## 主要改进

### 1. 流量多样性增强

#### 1.1 固定速率流 (30%)
- 流量速率保持恒定，不随时间变化
- 适用于稳定的业务流量模拟
- 配置参数：`traffic.flow_diversity.constant_rate_ratio`

#### 1.2 周期性变化流 (40%)
- 流量速率按正弦波规律周期性变化
- 模拟业务流量的周期性波动
- 配置参数：
  - `traffic.flow_diversity.periodic_change_ratio`
  - `traffic.flow_diversity.periodic_cycle` (周期长度)
  - `traffic.flow_diversity.periodic_amplitude` (变化幅度)

#### 1.3 随机变化流 (30%)
- 流量速率随机变化，模拟真实网络环境
- 保持原有的随机变化逻辑
- 配置参数：`traffic.flow_diversity.random_change_ratio`

### 2. 故障注入系统

#### 2.1 故障类型 (24种)

**完全丢包故障 (8种)**
- 流完全丢包：指定流在故障期间完全丢失
- 端口入方向完全丢包：指定端口入方向流量完全丢失
- 端口出方向完全丢包：指定端口出方向流量完全丢失
- 端口双向完全丢包：指定端口双向流量完全丢失
- 随机选择流完全丢包：随机选择多个流完全丢失

**部分丢包故障 (8种)**
- 流部分丢包：指定流在故障期间丢失50%的流量
- 端口入方向部分丢包：指定端口入方向丢失50%流量
- 端口出方向部分丢包：指定端口出方向丢失50%流量
- 端口双向部分丢包：指定端口双向丢失50%流量
- 随机选择流部分丢包：随机选择多个流丢失50%流量

**速率异常故障 (4种)**
- 突发流量异常：流量突然增加到3倍
- 流量抑制异常：流量被抑制到20%
- 流量震荡异常：流量出现震荡变化
- 随机速率异常：随机速率变化

**端口故障 (4种)**
- 链路断开：端口链路完全断开
- 链路震荡：端口链路出现震荡
- 端口拥塞：端口出现拥塞状态
- 错误率异常：端口错误率达到10%

#### 2.2 故障调度
- 故障间隔：1小时
- 故障持续时间：30分钟
- 总故障数量：24种
- 时间分布：覆盖24小时模拟周期

### 3. 异常检测评估系统

#### 3.1 多算法支持
- **统计方法 (Statistical)**：基于均值和标准差的异常检测
- **Z-score方法**：基于标准分数的异常检测
- **IQR方法**：基于四分位距的异常检测

#### 3.2 多敏感度设置
- **低敏感度 (Low)**：阈值高，不容易触发，误报少
- **中敏感度 (Medium)**：阈值中等，平衡检测率和误报率
- **高敏感度 (High)**：阈值低，容易触发，检测率高

#### 3.3 检测效果评估
- **检测率**：成功检测到的故障比例
- **误报率**：误报的异常比例
- **检测延迟**：从故障发生到检测到异常的时间
- **详细分析**：每个故障的检测情况分析

## 使用方法

### 1. 基本配置

```python
from SwitchTrafficSimulator import SimulatorConfig, SwitchTrafficSimulator

# 创建配置
config = SimulatorConfig()

# 设置流量多样性
config.set('traffic.flow_diversity.constant_rate_ratio', 0.3)
config.set('traffic.flow_diversity.periodic_change_ratio', 0.4)
config.set('traffic.flow_diversity.random_change_ratio', 0.3)

# 启用故障注入
config.set('fault_injection.enabled', True)
config.set('fault_injection.fault_schedule.max_faults', 24)
```

### 2. 运行增强模拟器

```python
# 创建模拟器
simulator = SwitchTrafficSimulator(config=config)

# 生成多样化流量
simulator.generate_flows()

# 注入故障
simulator.inject_faults()

# 模拟流量
simulator.simulate_traffic()

# 采样数据
simulator.sample_traffic()
```

### 3. 测试异常检测算法

```python
from SwitchTrafficSimulator import AnomalyDetector

# 测试不同算法和敏感度
algorithms = ['statistical', 'zscore', 'iqr']
sensitivities = ['low', 'medium', 'high']

for algorithm in algorithms:
    for sensitivity in sensitivities:
        detector = AnomalyDetector(
            algorithm=algorithm,
            sensitivity=sensitivity
        )
        
        # 运行检测
        for data_point in differences:
            detector.detect(data_point)
        
        # 评估检测效果
        evaluation = detector.evaluate_fault_detection(
            simulator.fault_records
        )
        
        print(f"{algorithm} + {sensitivity}: 检测率 {evaluation['detection_rate']*100:.1f}%")
```

### 4. 运行完整测试

```bash
python test_enhanced_simulator.py
```

## 输出文件

运行后会生成以下文件：

1. **fault_records.json**：故障注入记录
2. **detection_evaluation.json**：异常检测评估结果
3. **enhanced_simulator_config.json**：增强配置
4. **traffic_data.json**：流量数据
5. **sampled_data.json**：采样数据
6. **port_differences.csv**：端口差值数据

## 配置参数说明

### 流量多样性配置
```json
{
    "traffic": {
        "flow_diversity": {
            "constant_rate_ratio": 0.3,      // 固定速率流比例
            "periodic_change_ratio": 0.4,    // 周期性变化流比例
            "random_change_ratio": 0.3,      // 随机变化流比例
            "periodic_cycle": 3600,          // 周期性变化周期（秒）
            "periodic_amplitude": 0.5        // 周期性变化幅度
        }
    }
}
```

### 故障注入配置
```json
{
    "fault_injection": {
        "enabled": true,                     // 是否启用故障注入
        "fault_schedule": {
            "interval": 3600,                // 故障注入间隔（秒）
            "duration": 1800,                // 故障持续时间（秒）
            "max_faults": 24                 // 最大故障数量
        }
    }
}
```

## 技术特点

1. **可重复性**：固定随机种子，确保结果可重复
2. **灵活性**：支持多种流量模式和故障类型
3. **可扩展性**：易于添加新的故障类型和检测算法
4. **完整性**：提供完整的检测效果评估
5. **实用性**：适用于网络异常检测算法研究和测试

## 应用场景

1. **算法研究**：测试和比较不同异常检测算法
2. **性能评估**：评估检测算法的检测率和误报率
3. **参数调优**：优化检测算法的参数设置
4. **教学演示**：网络异常检测的教学和演示
5. **产品测试**：网络监控产品的功能测试

## 注意事项

1. 确保有足够的内存处理大量流量数据
2. 故障注入会增加计算复杂度
3. 建议使用固定随机种子以获得可重复结果
4. 可以根据需要调整故障类型和数量
5. 检测效果评估需要合理的容差设置 