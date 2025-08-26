#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强版交换机流量模拟器测试脚本
演示流量多样性和故障注入功能
"""

import os
import time
import json
from SwitchTrafficSimulator import SwitchTrafficSimulator, SimulatorConfig, AnomalyDetector

def main():
    """主函数：测试增强功能"""
    print("🚀 启动增强版交换机流量模拟器测试")
    print("=" * 70)
    
    # 1. 创建配置
    print("\n📋 步骤1: 创建增强配置")
    config = SimulatorConfig()
    
    # 设置流量多样性
    config.set('traffic.flow_diversity.constant_rate_ratio', 0.3)      # 30% 固定速率流
    config.set('traffic.flow_diversity.periodic_change_ratio', 0.4)    # 40% 周期性变化流
    config.set('traffic.flow_diversity.random_change_ratio', 0.3)      # 30% 随机变化流
    config.set('traffic.flow_diversity.periodic_cycle', 3600)          # 1小时周期
    config.set('traffic.flow_diversity.periodic_amplitude', 0.5)       # 50% 变化幅度
    
    # 启用故障注入
    config.set('fault_injection.enabled', True)
    config.set('fault_injection.fault_schedule.interval', 3600)        # 1小时间隔
    config.set('fault_injection.fault_schedule.duration', 1800)        # 30分钟持续时间
    config.set('fault_injection.fault_schedule.max_faults', 24)        # 24种故障
    
    # 设置随机种子确保可重复性
    config.set('simulator.random_seed', 42)
    
    print(f"   - 流量多样性配置:")
    print(f"     * 固定速率流: {config.get('traffic.flow_diversity.constant_rate_ratio')*100:.0f}%")
    print(f"     * 周期性变化流: {config.get('traffic.flow_diversity.periodic_change_ratio')*100:.0f}%")
    print(f"     * 随机变化流: {config.get('traffic.flow_diversity.random_change_ratio')*100:.0f}%")
    print(f"   - 故障注入配置:")
    print(f"     * 启用状态: {config.get('fault_injection.enabled')}")
    print(f"     * 故障间隔: {config.get('fault_injection.fault_schedule.interval')//3600}小时")
    print(f"     * 故障持续时间: {config.get('fault_injection.fault_schedule.duration')//60}分钟")
    print(f"     * 最大故障数: {config.get('fault_injection.fault_schedule.max_faults')}")
    
    # 2. 创建模拟器
    print("\n🔧 步骤2: 创建模拟器")
    simulator = SwitchTrafficSimulator(config=config)
    
    # 3. 生成多样化流量
    print("\n📊 步骤3: 生成多样化流量")
    simulator.generate_flows()
    
    # 4. 注入故障
    print("\n⚠️  步骤4: 注入故障")
    simulator.inject_faults()
    
    # 5. 模拟流量
    print("\n🔄 步骤5: 模拟流量")
    simulator.simulate_traffic()
    
    # 6. 采样数据
    print("\n📈 步骤6: 采样数据")
    simulator.sample_traffic()
    
    # 7. 计算差值
    print("\n🧮 步骤7: 计算端口差值")
    differences = simulator.calculate_differences()
    
    # 8. 测试不同算法的异常检测效果
    print("\n🔍 步骤8: 测试异常检测算法")
    
    algorithms = ['statistical', 'zscore', 'iqr']
    sensitivities = ['low', 'medium', 'high']
    
    detection_results = {}
    
    for algorithm in algorithms:
        for sensitivity in sensitivities:
            print(f"\n   测试算法: {algorithm}, 敏感度: {sensitivity}")
            
            # 创建检测器
            detector = AnomalyDetector(
                window_size=config.get('anomaly_detection.window_size', 10),
                algorithm=algorithm,
                sensitivity=sensitivity
            )
            
            # 运行检测
            anomaly_count = 0
            for data_point in differences:
                is_anomaly = detector.detect(data_point)
                if is_anomaly:
                    anomaly_count += 1
            
            # 评估检测效果
            evaluation = detector.evaluate_fault_detection(
                simulator.fault_records, 
                time_tolerance=300  # 5分钟容差
            )
            
            detection_results[f"{algorithm}_{sensitivity}"] = evaluation
            
            print(f"     - 检测到的异常数量: {anomaly_count}")
            print(f"     - 故障检测率: {evaluation['detection_rate']*100:.1f}%")
            print(f"     - 误报数量: {evaluation['false_positives']}")
            print(f"     - 误报率: {evaluation['false_positive_rate']*100:.1f}%")
    
    # 9. 保存结果
    print("\n💾 步骤9: 保存结果")
    
    # 保存故障记录
    with open('fault_records.json', 'w', encoding='utf-8') as f:
        json.dump(simulator.fault_records, f, indent=4, ensure_ascii=False)
    
    # 保存检测结果
    with open('detection_evaluation.json', 'w', encoding='utf-8') as f:
        json.dump(detection_results, f, indent=4, ensure_ascii=False)
    
    # 保存配置
    config.save_config('enhanced_simulator_config.json')
    
    # 10. 输出总结
    print("\n📊 检测效果总结:")
    print("=" * 50)
    
    best_detection = None
    best_rate = 0
    
    for key, result in detection_results.items():
        algorithm, sensitivity = key.split('_')
        detection_rate = result['detection_rate']
        false_positive_rate = result['false_positive_rate']
        
        print(f"{algorithm.upper()} + {sensitivity.upper()}:")
        print(f"  检测率: {detection_rate*100:.1f}%")
        print(f"  误报率: {false_positive_rate*100:.1f}%")
        print(f"  检测到的故障: {result['detected_faults']}/{result['total_faults']}")
        print()
        
        if detection_rate > best_rate:
            best_rate = detection_rate
            best_detection = key
    
    if best_detection:
        print(f"🏆 最佳检测算法: {best_detection}")
        print(f"   检测率: {best_rate*100:.1f}%")
    
    print("\n🎉 增强功能测试完成！")
    print("=" * 70)
    print("改进功能总结:")
    print("  ✓ 流量多样性 - 固定速率、周期性变化、随机变化")
    print("  ✓ 故障注入系统 - 24种不同类型的故障")
    print("  ✓ 异常检测评估 - 多算法、多敏感度对比")
    print("  ✓ 检测效果分析 - 检测率、误报率、延迟分析")
    print("  ✓ 可重复性 - 固定随机种子")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断程序")
    except Exception as e:
        print(f"\n\n❌ 程序运行出错: {e}")
        import traceback
        traceback.print_exc() 