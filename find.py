#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
from SwitchTrafficSimulator import SwitchTrafficSimulator, SimulatorConfig, AnomalyDetector


def main():
    # 创建与测试一致的配置
    config = SimulatorConfig()
    config.set('fault_injection.enabled', True)
    config.set('fault_injection.fault_schedule.interval', 3600)
    config.set('fault_injection.fault_schedule.duration', 1800)
    config.set('fault_injection.fault_schedule.max_faults', 24)
    config.set('simulator.random_seed', 44)

    simulator = SwitchTrafficSimulator(config=config)
    simulator.generate_flows()
    simulator.inject_faults()
    simulator.simulate_traffic()
    simulator.sample_traffic()
    differences = simulator.calculate_differences()

    # 使用statistical + low（当前文件内映射应为 enter=5, exit=3）
    detector = AnomalyDetector(
        window_size=config.get('anomaly_detection.window_size', 10),
        algorithm='statistical',
        sensitivity='low'
    )

    # 逐点检测
    anomaly_count = 0
    for dp in differences:
        if detector.detect(dp):
            anomaly_count += 1

    detector.finalize_intervals()

    # 评估并找出误报
    time_tolerance = 300
    eval_res = detector.evaluate_fault_detection(simulator.fault_records, time_tolerance=time_tolerance)

    fault_ranges = [
        (f['start_time'] - time_tolerance, f['end_time'] + time_tolerance)
        for f in simulator.fault_records
    ]

    false_positives = []
    for an in detector.anomaly_records:
        ts = an['timestamp']
        if not any(start <= ts <= end for start, end in fault_ranges):
            false_positives.append(ts)

    print("Anomalies total:", anomaly_count)
    print("Detected faults:", eval_res['detected_faults'], "/", eval_res['total_faults'])
    print("False positives count:", len(false_positives))
    print("False positives (timestamps):")
    print(false_positives)

    # 也保存到文件便于核对
    with open('last_false_positives.json', 'w', encoding='utf-8') as f:
        json.dump({
            'false_positives': false_positives,
            'tolerance': time_tolerance,
            'fault_records': simulator.fault_records,
        }, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
