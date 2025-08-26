import numpy as np
import pandas as pd
import csv
import json
import random
import matplotlib.pyplot as plt
from collections import defaultdict, deque
from tqdm import tqdm


import pickle

# 配置类
class SimulatorConfig:
    """模拟器配置类"""
    
    def __init__(self, config_file=None):
        # 默认配置
        self.default_config = {
            'simulator': {
                'N': 24,  # 端口数量
                'M': 1000,  # 单播流数量
                'simulation_duration': 86400,  # 模拟时长（秒）
                'sample_interval': 180,  # 采样间隔（秒）
                'random_seed': None  # 随机种子，None表示完全随机
            },
            'traffic': {
                'min_pps': 100,  # 最小PPS
                'max_pps': 10000,  # 最大PPS
                'change_interval_min': 20,  # 最小变化间隔
                'change_interval_max': 60,  # 最大变化间隔
                'change_probabilities': {
                    'no_change': 0.4,      # 不变概率
                    'small_increase': 0.15, # 小幅增加概率
                    'small_decrease': 0.15, # 小幅减少概率
                    'medium_increase': 0.10, # 中幅增加概率
                    'medium_decrease': 0.10, # 中幅减少概率
                    'large_increase': 0.05,  # 大幅增加概率
                    'large_decrease': 0.05   # 大幅减少概率
                },
                'change_magnitudes': {
                    'small': (0.05, 0.10),    # 小幅变化范围
                    'medium': (0.10, 0.20),   # 中幅变化范围
                    'large': (0.20, 0.40)     # 大幅变化范围
                },
                'flow_diversity': {
                    'constant_rate_ratio': 0.3,      # 固定速率流比例
                    'periodic_change_ratio': 0.4,    # 周期性变化流比例
                    'random_change_ratio': 0.3,      # 随机变化流比例
                    'periodic_cycle': 3600,          # 周期性变化周期（秒）
                    'periodic_amplitude': 0.5        # 周期性变化幅度
                }
            },
            'fault_injection': {
                'enabled': True,                    # 是否启用故障注入
                'fault_types': {
                    'complete_loss': True,          # 完全丢包故障
                    'partial_loss': True,           # 部分丢包故障
                    'rate_anomaly': True            # 速率异常故障
                },
                'fault_schedule': {
                    'interval': 3600,               # 故障注入间隔（秒）
                    'duration': 1800,               # 故障持续时间（秒）
                    'max_faults': 24                # 最大故障数量
                }
            },
            'anomaly_detection': {
                'window_size': 10,
                'algorithm': 'statistical',
                'sensitivity': 'medium',
                'enter_threshold': 10,
                'exit_threshold': 0.5
            },
            'congestion_detection': {
                'window_size': 5,
                'threshold': 0.8,
                'max_capacity': 1000000
            }
        }
        
        # 加载配置文件
        if config_file:
            self.load_config(config_file)
        else:
            self.config = self.default_config.copy()
    
    def load_config(self, config_file):
        """从JSON文件加载配置"""
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                user_config = json.load(f)
            
            # 递归合并配置
            self.config = self._merge_config(self.default_config, user_config)
            print(f"配置已从 {config_file} 加载")
        except FileNotFoundError:
            print(f"配置文件 {config_file} 不存在，使用默认配置")
            self.config = self.default_config.copy()
        except json.JSONDecodeError:
            print(f"配置文件 {config_file} 格式错误，使用默认配置")
            self.config = self.default_config.copy()
    
    def _merge_config(self, default, user):
        """递归合并配置"""
        result = default.copy()
        for key, value in user.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._merge_config(result[key], value)
            else:
                result[key] = value
        return result
    
    def save_config(self, config_file='simulator_config.json'):
        """保存配置到JSON文件"""
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, indent=4, ensure_ascii=False)
        print(f"配置已保存到 {config_file}")
    
    def get(self, key_path, default=None):
        """获取配置值，支持点号分隔的路径"""
        keys = key_path.split('.')
        value = self.config
        
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key_path, value):
        """设置配置值，支持点号分隔的路径"""
        keys = key_path.split('.')
        config = self.config
        
        # 导航到父级配置
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
        
        # 设置值
        config[keys[-1]] = value

# 保存数据
def save_simulator(simulator, filename='simulator_data.pkl'):
    with open(filename, 'wb') as f:
        pickle.dump(simulator, f)

# 加载数据
def load_simulator(filename='simulator_data.pkl'):
    with open(filename, 'rb') as f:
        simulator = pickle.load(f)
    
    # 确保所有必要的属性都存在（向后兼容）
    if hasattr(simulator, '_ensure_attributes'):
        simulator._ensure_attributes()
    
    return simulator

class SwitchTrafficSimulator:
    def __init__(self, config=None, N=None, M=None, random_seed=None):
        """
        初始化交换机流量模拟器
        
        参数:
        config: SimulatorConfig实例或配置文件路径
        N: 交换机端口数量 (8-100)，如果提供config则忽略
        M: 单播流数量 (100-N*100)，如果提供config则忽略
        random_seed: 随机种子，用于获得可重复的结果
        """
        if config is not None:
            if isinstance(config, str):
                self.config = SimulatorConfig(config)
            else:
                self.config = config
        else:
            self.config = SimulatorConfig()
        
        # 设置随机种子
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
            print(f"随机种子已设置为: {random_seed}")
        else:
            # 尝试从配置中获取随机种子
            config_seed = self.config.get('simulator.random_seed')
            if config_seed is not None:
                random.seed(config_seed)
                np.random.seed(config_seed)
                print(f"从配置加载随机种子: {config_seed}")
        
        # 设置其他参数
        if config is not None:
            if isinstance(config, str):
                self.config = SimulatorConfig(config)
            else:
                self.config = config
            
            self.N = self.config.get('simulator.N', 24)
            self.M = self.config.get('simulator.M', 1000)
            self.simulation_duration = self.config.get('simulator.simulation_duration', 86400)
            self.sample_interval = self.config.get('simulator.sample_interval', 180)
        else:
            self.config = SimulatorConfig()
            self.N = N or 24
            self.M = M or 1000
            self.simulation_duration = 86400
            self.sample_interval = 180
        
        self.ports = [f"Port_{i+1}" for i in range(self.N)]
        self.flows = []
        self.port_in_count = defaultdict(int)
        self.port_out_count = defaultdict(int)
        self.traffic_data = None
        self.sampled_data = None
        self.port_delays = None
        self.zero_flow_records = []
        self.disabled_port_records = []
        
        # 故障注入相关
        self.fault_records = []
        self.injected_faults = []
        
        # 确保所有必要的属性都存在
        self._ensure_attributes()
        
    def _ensure_attributes(self):
        """确保所有必要的属性都存在，用于向后兼容"""
        if not hasattr(self, 'simulation_duration'):
            self.simulation_duration = getattr(self, 'config', None) and self.config.get('simulator.simulation_duration', 86400) or 86400
        
        if not hasattr(self, 'sample_interval'):
            self.sample_interval = getattr(self, 'config', None) and self.config.get('simulator.sample_interval', 180) or 180
        
        if not hasattr(self, 'config'):
            self.config = SimulatorConfig()
        
        if not hasattr(self, 'ports'):
            self.ports = [f"Port_{i+1}" for i in range(self.N)]
        
        if not hasattr(self, 'flows'):
            self.flows = []
        
        if not hasattr(self, 'port_in_count'):
            self.port_in_count = defaultdict(int)
        
        if not hasattr(self, 'port_out_count'):
            self.port_out_count = defaultdict(int)
        
        if not hasattr(self, 'traffic_data'):
            self.traffic_data = None
        
        if not hasattr(self, 'sampled_data'):
            self.sampled_data = None
        
        if not hasattr(self, 'port_delays'):
            self.port_delays = None
        
        if not hasattr(self, 'zero_flow_records'):
            self.zero_flow_records = []
        
        if not hasattr(self, 'disabled_port_records'):
            self.disabled_port_records = []
        
        # 故障注入相关
        if not hasattr(self, 'fault_records'):
            self.fault_records = []
        
        if not hasattr(self, 'injected_faults'):
            self.injected_faults = []
    
    def generate_flows(self):
        """生成多样化的单播流配置"""
        # 确保每个端口的入方向流不超过100个
        port_in_usage = {port: 0 for port in self.ports}
        
        # 从配置获取参数
        min_pps = self.config.get('traffic.min_pps', 100)
        max_pps = self.config.get('traffic.max_pps', 10000)
        change_interval_min = self.config.get('traffic.change_interval_min', 20)
        change_interval_max = self.config.get('traffic.change_interval_max', 60)
        change_probs = self.config.get('traffic.change_probabilities', {})
        change_mags = self.config.get('traffic.change_magnitudes', {})
        
        # 获取流量多样性配置
        flow_diversity = self.config.get('traffic.flow_diversity', {})
        constant_rate_ratio = flow_diversity.get('constant_rate_ratio', 0.3)
        periodic_change_ratio = flow_diversity.get('periodic_change_ratio', 0.4)
        random_change_ratio = flow_diversity.get('random_change_ratio', 0.3)
        periodic_cycle = flow_diversity.get('periodic_cycle', 3600)
        periodic_amplitude = flow_diversity.get('periodic_amplitude', 0.5)
        
        # 计算各类型流的数量
        constant_count = int(self.M * constant_rate_ratio)
        periodic_count = int(self.M * periodic_change_ratio)
        random_count = self.M - constant_count - periodic_count
        
        print(f"流量多样性配置:")
        print(f"  - 固定速率流: {constant_count} 个 ({constant_rate_ratio*100:.1f}%)")
        print(f"  - 周期性变化流: {periodic_count} 个 ({periodic_change_ratio*100:.1f}%)")
        print(f"  - 随机变化流: {random_count} 个 ({random_change_ratio*100:.1f}%)")
        
        flow_index = 0
        
        # 1. 生成固定速率流
        for _ in range(constant_count):
            if flow_index >= self.M:
                break
                
            # 随机选择端口
            while True:
                in_port = random.choice(self.ports)
                out_port = random.choice([p for p in self.ports if p != in_port])
                if port_in_usage[in_port] < 100:
                    port_in_usage[in_port] += 1
                    break
            
            # 固定PPS值，不变化
            initial_pps = random.randint(min_pps, max_pps)
            
            self.flows.append({
                'in_port': in_port,
                'out_port': out_port,
                'initial_pps': initial_pps,
                'changes': [],  # 无变化
                'flow_type': 'constant',
                'flow_index': flow_index
            })
            flow_index += 1
        
        # 2. 生成周期性变化流
        for _ in range(periodic_count):
            if flow_index >= self.M:
                break
                
            # 随机选择端口
            while True:
                in_port = random.choice(self.ports)
                out_port = random.choice([p for p in self.ports if p != in_port])
                if port_in_usage[in_port] < 100:
                    port_in_usage[in_port] += 1
                    break
            
            # 初始PPS值
            initial_pps = random.randint(min_pps, max_pps)
            
            # 生成周期性变化点
            changes = []
            current_time = 0
            while current_time < self.simulation_duration:
                # 正弦波变化
                time_in_cycle = (current_time % periodic_cycle) / periodic_cycle
                change = periodic_amplitude * np.sin(2 * np.pi * time_in_cycle)
                changes.append((current_time, change))
                
                # 移动到下一个周期
                current_time += periodic_cycle
            
            self.flows.append({
                'in_port': in_port,
                'out_port': out_port,
                'initial_pps': initial_pps,
                'changes': changes,
                'flow_type': 'periodic',
                'flow_index': flow_index
            })
            flow_index += 1
        
        # 3. 生成随机变化流（原有逻辑）
        for _ in range(random_count):
            if flow_index >= self.M:
                break
                
            # 随机选择端口
            while True:
                in_port = random.choice(self.ports)
                out_port = random.choice([p for p in self.ports if p != in_port])
                if port_in_usage[in_port] < 100:
                    port_in_usage[in_port] += 1
                    break
            
            # 初始PPS值
            initial_pps = random.randint(min_pps, max_pps)
            
            # 生成速率变化点
            change_points = []
            current_time = 0
            while current_time < self.simulation_duration:
                interval = random.randint(change_interval_min, change_interval_max)
                current_time += interval
                if current_time < self.simulation_duration:
                    change_points.append(current_time)
            
            # 为每个变化点生成速率变化
            changes = []
            for t in change_points:
                prob = random.random()
                
                # 使用配置的概率分布
                if prob < change_probs.get('no_change', 0.4):
                    change = 0  # 不变
                elif prob < change_probs.get('no_change', 0.4) + change_probs.get('small_increase', 0.15):
                    mag = random.uniform(*change_mags.get('small', (0.05, 0.10)))
                    change = mag  # 小幅增加
                elif prob < change_probs.get('no_change', 0.4) + change_probs.get('small_increase', 0.15) + change_probs.get('small_decrease', 0.15):
                    mag = random.uniform(*change_mags.get('small', (0.05, 0.10)))
                    change = -mag  # 小幅减少
                elif prob < change_probs.get('no_change', 0.4) + change_probs.get('small_increase', 0.15) + change_probs.get('small_decrease', 0.15) + change_probs.get('medium_increase', 0.10):
                    mag = random.uniform(*change_mags.get('medium', (0.10, 0.20)))
                    change = mag  # 中幅增加
                elif prob < change_probs.get('no_change', 0.4) + change_probs.get('small_increase', 0.15) + change_probs.get('small_decrease', 0.15) + change_probs.get('medium_increase', 0.10) + change_probs.get('medium_decrease', 0.10):
                    mag = random.uniform(*change_mags.get('medium', (0.10, 0.20)))
                    change = -mag  # 中幅减少
                elif prob < change_probs.get('no_change', 0.4) + change_probs.get('small_increase', 0.15) + change_probs.get('small_decrease', 0.15) + change_probs.get('medium_increase', 0.10) + change_probs.get('medium_decrease', 0.10) + change_probs.get('large_increase', 0.05):
                    mag = random.uniform(*change_mags.get('large', (0.20, 0.40)))
                    change = mag  # 大幅增加
                else:
                    mag = random.uniform(*change_mags.get('large', (0.20, 0.40)))
                    change = -mag  # 大幅减少
                
                changes.append((t, change))
            
            self.flows.append({
                'in_port': in_port,
                'out_port': out_port,
                'initial_pps': initial_pps,
                'changes': changes,
                'flow_type': 'random',
                'flow_index': flow_index
            })
            flow_index += 1

        # 初始化流量置零记录
        self.zero_flow_records = []
        
        print(f"成功生成 {len(self.flows)} 个单播流")
        print(f"  - 固定速率流: {sum(1 for f in self.flows if f['flow_type'] == 'constant')}")
        print(f"  - 周期性变化流: {sum(1 for f in self.flows if f['flow_type'] == 'periodic')}")
        print(f"  - 随机变化流: {sum(1 for f in self.flows if f['flow_type'] == 'random')}")
    
    def disable_flow(self, flow_index, start_time, end_time):
        """
        记录需要将流量置零的流和时间范围
        
        参数:
        - flow_index: 要置零的单播流索引
        - start_time: 流量置零的开始时间(秒)
        - end_time: 流量置零的结束时间(秒)
        """
        if flow_index < 0 or flow_index >= len(self.flows):
            print(f"错误: 无效的流索引 {flow_index} (有效范围: 0-{len(self.flows)-1})")
            return
        
        if start_time < 0 or end_time > self.simulation_duration or start_time >= end_time:
            print(f"错误: 无效的时间范围 ({start_time}-{end_time})")
            return
        
        # 记录需要置零的流和时间范围
        self.zero_flow_records.append({
            'flow_index': flow_index,
            'start_time': start_time,
            'end_time': end_time
        })
        
        flow = self.flows[flow_index]
        print(f"已记录流 {flow_index} (入口: {flow['in_port']}, 出口: {flow['out_port']})")
        print(f"将在时间段 {start_time}-{end_time}s 内流量设为0")
    
    def disable_port(self, port_id, direction, start_time, end_time):
        """
        记录需要禁用端口通信的时间范围
        
        参数:
        - port_id: 要禁用的端口ID
        - direction: 禁用方向 ('in'/'out'/'both')
        - start_time: 禁用开始时间(秒)
        - end_time: 禁用结束时间(秒)
        """
        # 检查端口ID是否有效
        if port_id not in self.ports:
            print(f"错误: 无效的端口ID {port_id} (可用端口: {list(self.ports.keys())})")
            return
        
        # 检查方向参数是否有效
        if direction not in ['in', 'out', 'both']:
            print(f"错误: 无效的方向 '{direction}' (应为 'in', 'out' 或 'both')")
            return
        
        # 检查时间范围是否有效
        if start_time < 0 or end_time > self.simulation_duration or start_time >= end_time:
            print(f"错误: 无效的时间范围 ({start_time}-{end_time})")
            return
        
        # 记录需要禁用的端口和时间范围
        self.disabled_port_records.append({
            'port_id': port_id,
            'direction': direction,
            'start_time': start_time,
            'end_time': end_time
        })
        
        # 打印确认信息
        direction_desc = {
            'in': "入方向",
            'out': "出方向",
            'both': "双向"
        }[direction]
        
        print(f"已记录端口 {port_id} {direction_desc}禁用")
        print(f"将在时间段 {start_time}-{end_time}s 内禁止报文通过")

    def inject_faults(self):
        """注入故障：跳过第1小时，从第2到第24小时，每小时包含一段完全丢包与一段部分丢包"""
        if not self.config.get('fault_injection.enabled', True):
            print("故障注入已禁用")
            return
        
        fault_config = self.config.get('fault_injection', {})
        fault_schedule = fault_config.get('fault_schedule', {})
        interval = fault_schedule.get('interval', 3600)  # 每小时
        max_fault_hours = 20  # 最多20条（每小时1条）
        
        print(f"开始注入故障，间隔: {interval//3600}小时，方式: 跳过前4小时，其后每小时仅一条（奇数小时完全丢包，偶数小时部分丢包），最多20条")
        
        # 清空之前的故障记录
        self.fault_records = []
        self.injected_faults = []
        
        if len(self.flows) == 0:
            print("无可用流，跳过故障注入")
            return
        
        # 部分丢包比例循环序列
        partial_loss_ratios = [0.2, 0.4, 0.6, 0.8]
        fault_id = 0
        
        # 跳过前4小时，从第5小时开始
        first_fault_hour = 4  # 以0为起点的小时索引，4表示第5小时
        total_hours_after_skip = max(0, self.simulation_duration // interval - first_fault_hour)
        hours_available = min(max_fault_hours, total_hours_after_skip)
        for k in range(hours_available):
            hour_offset = first_fault_hour + k  # 小时偏移（以小时为单位）
            hour_start = hour_offset * interval
            hour_end = (hour_offset + 1) * interval
            hour_span = hour_end - hour_start
            
            # 选取不同的流：尽量分散到不同流
            flow_idx = (hour_offset - 1) % len(self.flows)
            
            # 随机生成一个子区间
            # 时长：10-40分钟
            comp_min = 10 * 60
            comp_max = 40 * 60
            comp_dur = random.randint(comp_min, min(comp_max, hour_span - 5*60))
            comp_start = random.randint(hour_start, hour_end - comp_dur)
            comp_end = comp_start + comp_dur

            # 因跳过了前4小时，这里的奇偶以 hour_offset 的奇偶性为准
            if hour_offset % 2 == 1:
                record = {
                    'fault_id': fault_id,
                    'fault_type': 'complete_loss',
                    'target': 'flow',
                    'target_id': flow_idx,
                    'severity': 0,
                    'start_time': comp_start,
                    'end_time': comp_end,
                    'duration': comp_dur,
                    'description': self._get_fault_description('complete_loss', 'flow', flow_idx, 0)
                }
                self.fault_records.append(record)
                self._execute_fault(record)
                fault_id += 1
            else:
                part_ratio = partial_loss_ratios[(hour_offset - 1) % len(partial_loss_ratios)]
                record = {
                    'fault_id': fault_id,
                    'fault_type': 'partial_loss',
                    'target': 'flow',
                    'target_id': flow_idx,
                    'severity': part_ratio,
                    'start_time': comp_start,
                    'end_time': comp_end,
                    'duration': comp_dur,
                    'description': self._get_fault_description('partial_loss', 'flow', flow_idx, part_ratio),
                    '_partial_loss_ratio': part_ratio
                }
                self.fault_records.append(record)
                self.injected_faults.append(record)
                print(f"已记录流 {record['target_id']} 部分丢包({int(record['severity']*100)}%)")
                print(f"将在时间段 {record['start_time']}-{record['end_time']}s 内按比例丢包")
                fault_id += 1
        
        print(f"成功注入 {len(self.fault_records)} 种故障")
        for fault in self.fault_records:
            print(f"  - 故障 {fault['fault_id']}: {fault['description']}")
            print(f"    时间: {fault['start_time']//3600}h-{(fault['start_time']+fault['duration'])//3600}h")
    
    def _get_fault_description(self, fault_type, target, target_id, severity):
        """生成故障描述"""
        descriptions = {
            'complete_loss': {
                'flow': f"流{target_id}完全丢包",
                'random_flows': "随机选择流完全丢包"
            },
            'partial_loss': {
                'flow': f"流{target_id}部分丢包({severity*100:.0f}%)",
                'random_flows': f"随机选择流部分丢包({severity*100:.0f}%)"
            }
        }
        return descriptions.get(fault_type, {}).get(target, f"未知故障: {fault_type}-{target}")
    
    def _execute_fault(self, fault_record):
        """执行具体的故障注入"""
        fault_type = fault_record['fault_type']
        target = fault_record['target']
        target_id = fault_record['target_id']
        severity = fault_record['severity']
        start_time = fault_record['start_time']
        end_time = fault_record['end_time']
        
        if fault_type == 'complete_loss':
            if target == 'flow':
                # 流完全丢包
                if target_id < len(self.flows):
                    self.disable_flow(target_id, start_time, end_time)
            elif target == 'random_flows':
                # 随机选择流完全丢包
                random_flows = random.sample(range(len(self.flows)), min(5, len(self.flows)))
                for flow_id in random_flows:
                    self.disable_flow(flow_id, start_time, end_time)
        
        elif fault_type == 'partial_loss':
            # 部分丢包通过修改流量数据实现
            fault_record['_partial_loss_ratio'] = severity
        
        # 记录已注入的故障
        self.injected_faults.append(fault_record)

    def simulate_traffic(self):
        """模拟24小时流量"""
        print(f"模拟{self.simulation_duration//3600}小时流量...")
        
        # 初始化数据结构
        traffic = {port: {'in': np.zeros(self.simulation_duration), 'out': np.zeros(self.simulation_duration)} for port in self.ports}
        
        # 第一阶段：生成基础流量（不考虑任何限制）
        for flow_idx, flow in enumerate(tqdm(self.flows)):
            in_port = flow['in_port']
            out_port = flow['out_port']
            current_pps = flow['initial_pps']
            change_idx = 0
            changes = flow['changes']
            
            for t in range(self.simulation_duration):
                # 检查是否需要改变速率
                if change_idx < len(changes) and t >= changes[change_idx][0]:
                    change = changes[change_idx][1]
                    current_pps = max(1, int(current_pps * (1 + change)))
                    change_idx += 1
                
                # 每秒的报文数
                traffic[in_port]['in'][t] += current_pps
                traffic[out_port]['out'][t] += current_pps
        
        # 第二阶段：应用zero_flow_records的影响
        for record in self.zero_flow_records:
            flow_idx = record['flow_index']
            start_time = record['start_time']
            end_time = record['end_time']
            
            if flow_idx < len(self.flows):
                flow = self.flows[flow_idx]
                in_port = flow['in_port']
                out_port = flow['out_port']
                
                # 获取该流在当前时间段的平均流量
                #avg_in_pps = np.mean(traffic[in_port]['in'][start_time:end_time])
                avg_out_pps = np.mean(traffic[out_port]['out'][start_time:end_time])
                
                # 计算该流在这段时间内的贡献比例
                #total_in_pps = traffic[in_port]['in'][start_time:end_time]
                #total_out_pps = traffic[out_port]['out'][start_time:end_time]
                
                # 减去该流的贡献
                #traffic[in_port]['in'][start_time:end_time] -= avg_in_pps
                traffic[out_port]['out'][start_time:end_time] -= avg_out_pps
        
        # 第三阶段：应用disabled_port_records的影响
        for record in self.disabled_port_records:
            port = record['port_id']
            start_time = record['start_time']
            end_time = record['end_time']
            direction = record['direction']
            
            if direction in ['in', 'both']:
                traffic[port]['in'][start_time:end_time] = 0
            if direction in ['in', 'out', 'both']:
                traffic[port]['out'][start_time:end_time] = 0
        
        # 第四阶段：应用部分丢包故障的影响
        for fault_record in self.fault_records:
            if fault_record['fault_type'] == 'partial_loss':
                target = fault_record['target']
                target_id = fault_record['target_id']
                loss_ratio = fault_record['_partial_loss_ratio']
                start_time = fault_record['start_time']
                end_time = fault_record['end_time']
                
                if target == 'flow':
                    # 流部分丢包
                    if target_id < len(self.flows):
                        flow = self.flows[target_id]
                        out_port = flow['out_port']
                        # 计算该流在这段时间内的贡献
                        flow_contribution = np.mean(traffic[out_port]['out'][start_time:end_time]) * loss_ratio
                        traffic[out_port]['out'][start_time:end_time] -= flow_contribution
                
                elif target == 'random_flows':
                    # 随机选择流部分丢包
                    random_flows = random.sample(range(len(self.flows)), min(5, len(self.flows)))
                    for flow_id in random_flows:
                        if flow_id < len(self.flows):
                            flow = self.flows[flow_id]
                            out_port = flow['out_port']
                            # 计算该流在这段时间内的贡献
                            flow_contribution = np.mean(traffic[out_port]['out'][start_time:end_time]) * loss_ratio
                            traffic[out_port]['out'][start_time:end_time] -= flow_contribution
        
        self.traffic_data = traffic

        # 保存为 JSON
        json_ready_data = {
            port: {'in': data['in'].tolist(), 'out': data['out'].tolist()}
            for port, data in self.traffic_data.items()
        }
        with open('traffic_data.json', 'w', encoding='utf-8') as f:
            json.dump(json_ready_data, f, indent=4)
        
        print(f"流量数据已保存到traffic_data.json")

    def sample_traffic(self):
        """每3分钟采样一次端口统计信息"""
        print(f"采样{self.sample_interval//60}分钟统计数据...")
        
        samples = []
        sample_interval = self.sample_interval
        
        # 为每个端口分配固定的随机延迟(0-3秒)
        port_delays = {port: random.random() for port in self.ports}  #{port: random.randint(0, 3) for port in self.ports}
        print("\n端口延迟分配情况:")
        for port, delay in port_delays.items():
            print(f"端口 {port}: {delay} 秒")
        
        for t in tqdm(range(0, self.simulation_duration, sample_interval)):
            # 计算采样窗口
            window_start = max(0, t - sample_interval)
            window_end = t
            
            # 收集每个端口的入出报文总数
            port_stats = []
            for port in self.ports:
                in_total = int(np.sum(self.traffic_data[port]['in'][window_start:window_end]) + self.traffic_data[port]['in'][window_end+1] * port_delays[port])
                out_total = int(np.sum(self.traffic_data[port]['out'][window_start:window_end]) + self.traffic_data[port]['out'][window_end+1] * port_delays[port])
                port_stats.append((port, in_total, out_total))
            
            samples.append({
                'timestamp': window_end,  # 使用window_end作为时间戳
                'port_stats': port_stats
            })
        
        self.sampled_data = samples
        self.port_delays = port_delays  # 保存端口延迟信息供后续使用

        with open('sampled_data.json', 'w', encoding='utf-8') as f:
            json.dump(samples, f, indent=4)
        print(f"\n采样数据已保存到sampled_data.json")

    def calculate_differences(self, output_file='port_differences.csv'):
        """计算所有端口的入出报文差值之和的时间序列并输出到CSV文件"""
        differences = []
        for sample in self.sampled_data:
            timestamp = sample['timestamp']
            total_diff = 0  # 存储所有端口的 in_total - out_total 之和
            
            for port_stat in sample['port_stats']:
                _, in_total, out_total = port_stat  # 解包元组
                diff = in_total - out_total
                total_diff += diff
            
            differences.append({
                'timestamp': timestamp,
                'total_diff': abs(total_diff)
            })
        
        # 写入CSV文件
        with open(output_file, mode='w', newline='') as csvfile:
            fieldnames = ['timestamp', 'total_diff']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            writer.writerows(differences)
        
        return differences

       
    def get_port_stats(self, port):
        """获取指定端口的所有统计信息"""
        stats = []
        for sample in self.sampled_data:
            for p, in_total, out_total in sample['port_stats']:
                if p == port:
                    stats.append((in_total, out_total))
                    break
        return stats
    
    def analyze_loss(self, differences, change_rate_threshold=10, threshold=0.1):
        """
        分析丢包情况
        
        参数:
        - differences: 入出报文差值数据
        - change_rate_threshold: 变化率阈值
        - threshold: 丢包率阈值
        
        返回:
        - 丢包分析报告
        """
        print("分析丢包情况...")
        
        loss_report = {
            'total_samples': len(differences),
            'anomaly_periods': [],
            'loss_statistics': {},
            'recommendations': []
        }
        
        # 分析异常时间段
        current_anomaly = None
        for i, data_point in enumerate(differences):
            timestamp = data_point['timestamp']
            total_diff = data_point['total_diff']
            
            # 检测异常开始
            if current_anomaly is None and total_diff > change_rate_threshold * 1000:
                current_anomaly = {
                    'start_time': timestamp,
                    'start_value': total_diff,
                    'max_value': total_diff,
                    'duration': 0
                }
            # 检测异常结束
            elif current_anomaly is not None and total_diff <= threshold * 1000:
                current_anomaly['end_time'] = timestamp
                current_anomaly['end_value'] = total_diff
                current_anomaly['duration'] = timestamp - current_anomaly['start_time']
                
                # 计算丢包率
                if current_anomaly['start_value'] > 0:
                    loss_rate = (current_anomaly['max_value'] - current_anomaly['end_value']) / current_anomaly['max_value']
                    current_anomaly['loss_rate'] = loss_rate
                
                loss_report['anomaly_periods'].append(current_anomaly)
                current_anomaly = None
            
            # 更新异常期间的最大值
            if current_anomaly is not None:
                current_anomaly['max_value'] = max(current_anomaly['max_value'], total_diff)
        
        # 处理未结束的异常
        if current_anomaly is not None:
            current_anomaly['end_time'] = differences[-1]['timestamp']
            current_anomaly['duration'] = current_anomaly['end_time'] - current_anomaly['start_time']
            loss_report['anomaly_periods'].append(current_anomaly)
        
        # 统计丢包情况
        if loss_report['anomaly_periods']:
            total_anomaly_time = sum(period['duration'] for period in loss_report['anomaly_periods'])
            total_simulation_time = differences[-1]['timestamp'] - differences[0]['timestamp']
            
            loss_report['loss_statistics'] = {
                'total_anomaly_periods': len(loss_report['anomaly_periods']),
                'total_anomaly_time': total_anomaly_time,
                'anomaly_time_percentage': (total_anomaly_time / total_simulation_time) * 100,
                'average_anomaly_duration': total_anomaly_time / len(loss_report['anomaly_periods']),
                'max_anomaly_value': max(period['max_value'] for period in loss_report['anomaly_periods']),
                'min_anomaly_value': min(period['max_value'] for period in loss_report['anomaly_periods'])
            }
            
            # 生成建议
            if loss_report['loss_statistics']['anomaly_time_percentage'] > 5:
                loss_report['recommendations'].append("异常时间占比过高，建议检查网络配置")
            
            if loss_report['loss_statistics']['average_anomaly_duration'] > 3600:
                loss_report['recommendations'].append("异常持续时间过长，建议检查设备状态")
        
        # 保存分析报告
        with open('loss_analysis_report.json', 'w', encoding='utf-8') as f:
            json.dump(loss_report, f, indent=4, ensure_ascii=False)
        
        print(f"丢包分析报告已保存到 loss_analysis_report.json")
        return loss_report
    
    def analyze_delay(self):
        """
        分析端口延迟情况
        
        返回:
        - 延迟分析报告
        """
        if not hasattr(self, 'port_delays') or self.port_delays is None:
            print("错误: 没有可用的延迟数据，请先运行 sample_traffic()")
            return None
        
        print("分析端口延迟情况...")
        
        delay_report = {
            'port_delays': {},
            'delay_statistics': {},
            'delay_ranking': [],
            'recommendations': []
        }
        
        # 分析每个端口的延迟
        delays = list(self.port_delays.values())
        for port, delay in self.port_delays.items():
            delay_report['port_delays'][port] = {
                'delay_seconds': delay,
                'delay_ms': delay * 1000,
                'status': 'normal' if delay < 0.5 else 'high' if delay < 1.0 else 'very_high'
            }
        
        # 统计延迟情况
        delay_report['delay_statistics'] = {
            'total_ports': len(self.port_delays),
            'average_delay': np.mean(delays),
            'median_delay': np.median(delays),
            'std_delay': np.std(delays),
            'min_delay': np.min(delays),
            'max_delay': np.max(delays),
            'normal_delay_ports': sum(1 for d in delays if d < 0.5),
            'high_delay_ports': sum(1 for d in delays if 0.5 <= d < 1.0),
            'very_high_delay_ports': sum(1 for d in delays if d >= 1.0)
        }
        
        # 延迟排名
        sorted_ports = sorted(self.port_delays.items(), key=lambda x: x[1], reverse=True)
        delay_report['delay_ranking'] = [
            {'port': port, 'delay': delay, 'rank': i+1}
            for i, (port, delay) in enumerate(sorted_ports)
        ]
        
        # 生成建议
        if delay_report['delay_statistics']['very_high_delay_ports'] > 0:
            delay_report['recommendations'].append(
                f"发现{delay_report['delay_statistics']['very_high_delay_ports']}个端口延迟过高，建议检查链路质量"
            )
        
        if delay_report['delay_statistics']['average_delay'] > 0.5:
            delay_report['recommendations'].append("平均延迟较高，建议优化网络配置")
        
        # 保存延迟分析报告
        with open('delay_analysis_report.json', 'w', encoding='utf-8') as f:
            json.dump(delay_report, f, indent=4, ensure_ascii=False)
        
        print(f"延迟分析报告已保存到 delay_analysis_report.json")
        return delay_report
    
    def detect_congestion(self, window_size=None, threshold=None):
        """
        检测网络拥塞情况
        
        参数:
        - window_size: 检测窗口大小（采样点数），如果为None则使用配置值
        - threshold: 拥塞阈值（端口利用率），如果为None则使用配置值
        
        返回:
        - 拥塞检测报告
        """
        if not hasattr(self, 'sampled_data') or self.sampled_data is None:
            print("错误: 没有可用的采样数据，请先运行 sample_traffic()")
            return None
        
        # 使用配置参数或传入参数
        window_size = window_size or self.config.get('congestion_detection.window_size', 5)
        threshold = threshold or self.config.get('congestion_detection.threshold', 0.8)
        max_capacity = self.config.get('congestion_detection.max_capacity', 1000000)
        
        print("检测网络拥塞情况...")
        
        congestion_report = {
            'congestion_periods': [],
            'congestion_statistics': {},
            'port_utilization': {},
            'recommendations': []
        }
        
        # 计算每个端口的利用率
        for port in self.ports:
            port_utilization = []
            for sample in self.sampled_data:
                for p, in_total, out_total in sample['port_stats']:
                    if p == port:
                        # 计算采样间隔内的平均利用率
                        total_traffic = in_total + out_total
                        utilization = min(total_traffic / max_capacity, 1.0)
                        port_utilization.append({
                            'timestamp': sample['timestamp'],
                            'utilization': utilization,
                            'in_traffic': in_total,
                            'out_traffic': out_total
                        })
                        break
            
            congestion_report['port_utilization'][port] = port_utilization
        
        # 检测拥塞时间段
        for port in self.ports:
            utilizations = congestion_report['port_utilization'][port]
            
            # 使用滑动窗口检测拥塞
            for i in range(len(utilizations) - window_size + 1):
                window_utils = [utilizations[j]['utilization'] for j in range(i, i + window_size)]
                avg_utilization = np.mean(window_utils)
                
                if avg_utilization > threshold:
                    # 检测到拥塞
                    start_time = utilizations[i]['timestamp']
                    end_time = utilizations[i + window_size - 1]['timestamp']
                    
                    # 检查是否与现有拥塞时间段重叠
                    overlap = False
                    for period in congestion_report['congestion_periods']:
                        if (period['port'] == port and 
                            not (end_time < period['start_time'] or start_time > period['end_time'])):
                            overlap = True
                            # 扩展现有时间段
                            period['start_time'] = min(period['start_time'], start_time)
                            period['end_time'] = max(period['end_time'], end_time)
                            period['max_utilization'] = max(period['max_utilization'], max(window_utils))
                            break
                    
                    if not overlap:
                        congestion_report['congestion_periods'].append({
                            'port': port,
                            'start_time': start_time,
                            'end_time': end_time,
                            'duration': end_time - start_time,
                            'max_utilization': max(window_utils),
                            'avg_utilization': avg_utilization
                        })
        
        # 统计拥塞情况
        if congestion_report['congestion_periods']:
            total_congestion_time = sum(period['duration'] for period in congestion_report['congestion_periods'])
            total_simulation_time = self.sampled_data[-1]['timestamp'] - self.sampled_data[0]['timestamp']
            
            congestion_report['congestion_statistics'] = {
                'total_congestion_periods': len(congestion_report['congestion_periods']),
                'total_congestion_time': total_congestion_time,
                'congestion_time_percentage': (total_congestion_time / total_simulation_time) * 100,
                'average_congestion_duration': total_congestion_time / len(congestion_report['congestion_periods']),
                'max_utilization': max(period['max_utilization'] for period in congestion_report['congestion_periods']),
                'affected_ports': len(set(period['port'] for period in congestion_report['congestion_periods']))
            }
            
            # 生成建议
            if congestion_report['congestion_statistics']['congestion_time_percentage'] > 10:
                congestion_report['recommendations'].append("拥塞时间占比过高，建议增加网络带宽或优化流量调度")
            
            if congestion_report['congestion_statistics']['max_utilization'] > 0.95:
                congestion_report['recommendations'].append("端口利用率接近饱和，建议立即扩容")
        
        # 保存拥塞检测报告
        with open('congestion_detection_report.json', 'w', encoding='utf-8') as f:
            json.dump(congestion_report, f, indent=4, ensure_ascii=False)
        
        print(f"拥塞检测报告已保存到 congestion_detection_report.json")
        return congestion_report

class AnomalyDetector:
    def __init__(self, window_size=10, algorithm='statistical', sensitivity='medium', custom_sensitivity=None):
        """
        初始化异常检测器
        
        参数:
        - window_size: 滑动窗口大小
        - algorithm: 检测算法 ('statistical', 'zscore', 'iqr', 'isolation_forest')
        - sensitivity: 敏感度 ('very_low', 'low', 'medium', 'high', 'very_high')
        - custom_sensitivity: 自定义敏感度配置字典
        """
        self.window = deque(maxlen=window_size)
        self.state = "normal"
        self.history_mean = 0
        self.history_std = 0
        self.anomaly_records = []
        self.algorithm = algorithm
        self.sensitivity = sensitivity
        
        # 新增：记录异常区间
        self.anomaly_intervals = []
        self._current_interval_start = None
        self._last_timestamp = None
        
        # 根据敏感度设置阈值 - 修复：为不同算法设置不同的阈值
        self.sensitivity_multipliers = {
            'very_low': {
                'statistical': {'enter': 25, 'exit': 0.9},
                'zscore': {'enter': 4.0, 'exit': 1.2},
                'iqr': {'enter': 3.5, 'exit': 0.7}
            },
            'low': {
                'statistical': {'enter': 5, 'exit': 3},
                'zscore': {'enter': 3.0, 'exit': 0.7},
                'iqr': {'enter': 2.5, 'exit': 0.6}
            },
            'medium': {
                'statistical': {'enter': 15, 'exit': 0.6},
                'zscore': {'enter': 2.5, 'exit': 0.5},
                'iqr': {'enter': 2.0, 'exit': 0.5}
            },
            'high': {
                'statistical': {'enter': 10, 'exit': 0.4},
                'zscore': {'enter': 2.0, 'exit': 0.4},
                'iqr': {'enter': 1.5, 'exit': 0.4}
            },
            'very_high': {
                'statistical': {'enter': 5, 'exit': 0.3},
                'zscore': {'enter': 1.5, 'exit': 0.3},
                'iqr': {'enter': 1.0, 'exit': 0.3}
            }
        }
        
        # 如果提供了自定义敏感度配置，则使用自定义配置
        if custom_sensitivity:
            self.sensitivity_multipliers.update(custom_sensitivity)
        
        # 验证敏感度级别是否存在
        if sensitivity not in self.sensitivity_multipliers:
            print(f"警告: 未知的敏感度级别 '{sensitivity}'，使用 'medium' 作为默认值")
            sensitivity = 'medium'
        
        # 获取对应算法的阈值
        self.multipliers = self.sensitivity_multipliers[sensitivity].get(algorithm, self.sensitivity_multipliers[sensitivity]['statistical'])
        
        # 调试信息
        print(f"调试: 算法={algorithm}, 敏感度={sensitivity}, 阈值={self.multipliers}")
        
    def update_window(self, val):
        """更新滑动窗口（仅在normal状态下更新）"""
        self.window.append(val)
        
    def check_enter_condition_statistical(self, val):
        """统计方法检测进入异常状态"""
        if len(self.window) < 2:
            return False
        
        mean = np.mean(self.window)
        std = np.std(self.window)
        
        if mean == 0 or std == 0:
            return False
        
        # 修复：使用相对变化和绝对变化两个条件
        relative_change = (val - mean) / mean if mean > 0 else 0
        absolute_change = (val - mean) / std if std > 0 else 0
        
        return relative_change > self.multipliers['enter'] or absolute_change > self.multipliers['enter']
    
    def check_enter_condition_zscore(self, val):
        """Z-score方法检测进入异常状态"""
        if len(self.window) < 2:
            return False
        
        mean = np.mean(self.window)
        std = np.std(self.window)
        
        if std == 0:
            return False
        
        z_score = abs((val - mean) / std)
        return z_score > self.multipliers['enter']
    
    def check_enter_condition_iqr(self, val):
        """IQR方法检测进入异常状态"""
        if len(self.window) < 4:
            return False
        
        sorted_vals = sorted(self.window)
        q1 = np.percentile(sorted_vals, 25)
        q3 = np.percentile(sorted_vals, 75)
        iqr = q3 - q1
        
        if iqr == 0:
            return False
        
        upper_bound = q3 + self.multipliers['enter'] * iqr
        lower_bound = q1 - self.multipliers['enter'] * iqr
        return val > upper_bound or val < lower_bound
    
    def check_enter_condition(self, val):
        """根据选择的算法检查进入异常状态的条件"""
        if self.algorithm == 'statistical':
            return self.check_enter_condition_statistical(val)
        elif self.algorithm == 'zscore':
            return self.check_enter_condition_zscore(val)
        elif self.algorithm == 'iqr':
            return self.check_enter_condition_iqr(val)
        else:
            return self.check_enter_condition_statistical(val)

    def check_exit_condition(self, val):
        """检查退出异常状态的条件"""
        if self.history_mean == 0:
            return False
        
        # 修复：根据算法使用不同的退出条件
        if self.algorithm == 'statistical':
            relative_change = (val - self.history_mean) / self.history_mean if self.history_mean > 0 else 0
            return abs(relative_change) < self.multipliers['exit']
        elif self.algorithm == 'zscore':
            z_score = abs((val - self.history_mean) / self.history_std) if self.history_std > 0 else 0
            return z_score < self.multipliers['exit']
        elif self.algorithm == 'iqr':
            # 对于IQR，检查是否回到正常范围
            if len(self.window) >= 4:
                sorted_vals = sorted(self.window)
                q1 = np.percentile(sorted_vals, 25)
                q3 = np.percentile(sorted_vals, 75)
                iqr = q3 - q1
                if iqr > 0:
                    upper_bound = q3 + self.multipliers['exit'] * iqr
                    lower_bound = q1 - self.multipliers['exit'] * iqr
                    return lower_bound <= val <= upper_bound
            return False
        else:
            relative_change = (val - self.history_mean) / self.history_mean if self.history_mean > 0 else 0
            return abs(relative_change) < self.multipliers['exit']

    def detect(self, data_point):
        """处理新数据点（输入需包含timestamp和total_diff）"""
        val = data_point['total_diff']
        timestamp = data_point['timestamp']
        self._last_timestamp = timestamp
        
        if self.state == "normal":
            if len(self.window) >= 1:
                if self.check_enter_condition(val):
                    # 记录触发时刻的历史统计量
                    self.history_mean = np.mean(self.window)
                    self.history_std = np.std(self.window)
                    # 进入异常状态并记录
                    self.state = "exception"
                    self._current_interval_start = timestamp
                    self.anomaly_records.append(data_point)
                    print(f"[EXCEPTION START] {timestamp} | value: {val:.2f} | algorithm: {self.algorithm}")
                    return True
                
            self.update_window(val)
            return False
            
        elif self.state == "exception":
            if self.check_exit_condition(val):
                self.state = "normal"
                self.update_window(val)
                # 记录异常区间
                if self._current_interval_start is not None:
                    self.anomaly_intervals.append({
                        'start_time': self._current_interval_start,
                        'end_time': timestamp
                    })
                    self._current_interval_start = None
                print(f"[EXCEPTION END] {timestamp} | value: {val:.2f}")
            else:
                self.anomaly_records.append(data_point)
            return True
    
    def finalize_intervals(self):
        """在数据流结束时收尾未关闭的异常区间"""
        if self.state == "exception" and self._current_interval_start is not None and self._last_timestamp is not None:
            self.anomaly_intervals.append({
                'start_time': self._current_interval_start,
                'end_time': self._last_timestamp
            })
            self._current_interval_start = None
    
    def get_detection_summary(self):
        """获取检测结果摘要"""
        if not self.anomaly_records:
            return "未检测到异常"
        
        total_anomalies = len(self.anomaly_records)
        if self.state == "exception":
            total_anomalies += 1  # 包括当前正在进行的异常
        
        return {
            'total_anomalies': total_anomalies,
            'current_state': self.state,
            'algorithm': self.algorithm,
            'sensitivity': self.sensitivity,
            'window_size': self.window.maxlen,
            'anomaly_records': self.anomaly_records,
            'anomaly_intervals': self.anomaly_intervals
        }
    
    def evaluate_fault_detection(self, fault_records, time_tolerance=300):
        """
        评估故障检测效果
        
        参数:
        - fault_records: 故障记录列表
        - time_tolerance: 时间容差（秒），检测到异常的时间与故障时间的允许偏差
        
        返回:
        - 检测效果评估报告
        """
        if not fault_records:
            return {
                'total_faults': 0,
                'detected_faults': 0,
                'detection_rate': 0.0,
                'false_positives': 0,
                'detection_details': []
            }
        
        # 分析每个故障的检测情况
        detection_details = []
        detected_faults = 0
        false_positives = 0
        
        for fault in fault_records:
            fault_start = fault['start_time']
            fault_end = fault['end_time']
            fault_duration = fault['duration']
            
            # 查找在故障时间段内检测到的异常
            detected_anomalies = []
            for anomaly in self.anomaly_records:
                anomaly_time = anomaly['timestamp']
                
                # 检查异常时间是否在故障时间范围内（考虑容差）
                if (fault_start - time_tolerance <= anomaly_time <= fault_end + time_tolerance):
                    detected_anomalies.append(anomaly)
            
            # 判断故障是否被检测到
            is_detected = len(detected_anomalies) > 0
            
            if is_detected:
                detected_faults += 1
            
            # 计算检测延迟
            detection_delay = None
            if detected_anomalies:
                first_detection = min(anomaly['timestamp'] for anomaly in detected_anomalies)
                detection_delay = max(0, first_detection - fault_start)
            
            detection_details.append({
                'fault_id': fault['fault_id'],
                'fault_type': fault['fault_type'],
                'target': fault['target'],
                'description': fault['description'],
                'start_time': fault_start,
                'end_time': fault_end,
                'duration': fault_duration,
                'is_detected': is_detected,
                'detected_anomalies': detected_anomalies,
                'detection_delay': detection_delay,
                'anomaly_count': len(detected_anomalies)
            })
        
        # 计算误报（检测到异常但没有对应故障的时间段）
        fault_time_ranges = [(f['start_time'] - time_tolerance, f['end_time'] + time_tolerance) 
                           for f in fault_records]
        
        for anomaly in self.anomaly_records:
            anomaly_time = anomaly['timestamp']
            is_false_positive = True
            
            for start, end in fault_time_ranges:
                if start <= anomaly_time <= end:
                    is_false_positive = False
                    break
            
            if is_false_positive:
                false_positives += 1
        
        # 计算检测率
        detection_rate = detected_faults / len(fault_records) if fault_records else 0.0
        
        return {
            'total_faults': len(fault_records),
            'detected_faults': detected_faults,
            'detection_rate': detection_rate,
            'false_positives': false_positives,
            'false_positive_rate': false_positives / len(self.anomaly_records) if self.anomaly_records else 0.0,
            'detection_details': detection_details,
            'algorithm': self.algorithm,
            'sensitivity': self.sensitivity,
            'time_tolerance': time_tolerance
        }

# 新增：基准评测各算法/敏感度，并对比区间
def benchmark_detection_methods(simulator, differences, time_tolerance=300):
    methods = [
        ('statistical', 'low'), ('statistical', 'medium'), ('statistical', 'high'),
        ('zscore', 'low'), ('zscore', 'medium'), ('zscore', 'high'),
        ('iqr', 'low'), ('iqr', 'medium'), ('iqr', 'high')
    ]
    report = {
        'methods': [],
        'fault_intervals': [
            {
                'fault_id': f['fault_id'],
                'type': f['fault_type'],
                'target': f['target'],
                'target_id': f['target_id'],
                'start_time': f['start_time'],
                'end_time': f['end_time'],
                'duration': f['duration'],
                'severity': f.get('severity')
            }
            for f in simulator.fault_records
        ]
    }
    
    for algo, sens in methods:
        detector = AnomalyDetector(
            window_size=simulator.config.get('anomaly_detection.window_size', 10),
            algorithm=algo,
            sensitivity=sens
        )
        for dp in differences:
            detector.detect(dp)
        detector.finalize_intervals()
        eval_res = detector.evaluate_fault_detection(simulator.fault_records, time_tolerance=time_tolerance)
        
        # 区间对比：为每个故障找到重叠的异常区间
        interval_matches = []
        for f in simulator.fault_records:
            overlaps = []
            for iv in detector.anomaly_intervals:
                start = max(f['start_time'], iv['start_time'])
                end = min(f['end_time'], iv['end_time'])
                if end >= start:
                    overlaps.append({'start_time': start, 'end_time': end, 'overlap_duration': end - start})
            interval_matches.append({
                'fault_id': f['fault_id'],
                'fault_window': {'start_time': f['start_time'], 'end_time': f['end_time']},
                'matched_anomaly_intervals': overlaps
            })
        
        method_entry = {
            'algorithm': algo,
            'sensitivity': sens,
            'detection_rate': eval_res['detection_rate'],
            'false_positive_rate': eval_res['false_positive_rate'],
            'false_positives': eval_res['false_positives'],
            'total_faults': eval_res['total_faults'],
            'detected_faults': eval_res['detected_faults'],
            'interval_matches': interval_matches,
            'anomaly_intervals': detector.anomaly_intervals
        }
        report['methods'].append(method_entry)
        
        # 控制台概要输出
        print(f"方法: {algo}_{sens}")
        print(f"  检测率: {eval_res['detection_rate']*100:.1f}% | 误报率: {eval_res['false_positive_rate']*100:.1f}%")
        # 展示前3条区间对比
        for m in interval_matches[:3]:
            fw = m['fault_window']
            print(f"  故障 {m['fault_id']} 区间: {fw['start_time']}-{fw['end_time']} | 匹配异常段数: {len(m['matched_anomaly_intervals'])}")
    
    # 保存JSON
    with open('detection_benchmark_report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=4, ensure_ascii=False)
    print("基准评测已保存到 detection_benchmark_report.json")

# 示例用法
if __name__ == "__main__":
    create_new_simulator = 0
    create_new_traffic = 1

    if create_new_traffic == 1:
        if create_new_simulator == 1:
            # 创建配置和模拟器
            config = SimulatorConfig()
            simulator = SwitchTrafficSimulator(config=config)
            
            # 1. 生成单播流配置
            simulator.generate_flows()
            save_simulator(simulator, 'simulator_data.pkl')
        else:
            simulator = load_simulator('simulator_data.pkl')

        # 1.5. 设置单播流量置零
        #simulator.disable_flow(10, 100, 1000)
        #simulator.disable_flow(20, 180, 1080)
        simulator.disable_flow(15, 4000, 5000)


        # 2. 模拟流量
        simulator.simulate_traffic()
        
        save_simulator(simulator, 'simulate_traffic.pkl')
    else:
        simulator = load_simulator('simulate_traffic.pkl')
    
    # 3. 采样统计数据
    simulator.sample_traffic()
    
    # 4. 计算入出报文差值
    differences = simulator.calculate_differences()
    
    # 5. 分析丢包情况
    loss_report = simulator.analyze_loss(differences, change_rate_threshold=10, threshold=0.1)
    
    # 6. 分析延迟情况
    delay_report = simulator.analyze_delay()
    
    # 7. 检测拥塞情况
    congestion_report = simulator.detect_congestion()
    
    # 8. 异常检测
    # 初始化检测器（使用配置参数）
    config = simulator.config
    detector = AnomalyDetector(
        window_size=config.get('anomaly_detection.window_size', 10),
        algorithm=config.get('anomaly_detection.algorithm', 'statistical'),
        sensitivity=config.get('anomaly_detection.sensitivity', 'medium')
    )
    
    # 运行检测并收集结果
    results = []
    for data_point in differences:
        is_anomaly = detector.detect(data_point)
        results.append(is_anomaly)
    
    # 9. 输出检测摘要
    detection_summary = detector.get_detection_summary()
    print("\n=== 异常检测摘要 ===")
    if isinstance(detection_summary, dict):
        print(f"检测算法: {detection_summary['algorithm']}")
        print(f"敏感度: {detection_summary['sensitivity']}")
        print(f"检测到的异常数量: {detection_summary['total_anomalies']}")
        print(f"当前状态: {detection_summary['current_state']}")
    else:
        print(detection_summary)
    
    # 10. 保存配置
    if hasattr(simulator, 'config'):
        simulator.config.save_config()
    
    # 11. 基准评测
    benchmark_detection_methods(simulator, differences)

    print("\n所有分析完成！")

