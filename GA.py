import numpy as np
import random
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional, Any
import json
import time
from collections import defaultdict
import math
import sys
import os
from datetime import datetime
import matplotlib as mpl
from matplotlib import font_manager as fm

# 尝试设置中文字体以避免中文字符缺失警告
try:
    preferred_fonts = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Arial Unicode MS']
    available_names = {f.name for f in fm.fontManager.ttflist}
    for pf in preferred_fonts:
        if pf in available_names:
            mpl.rcParams['font.sans-serif'] = [pf]
            mpl.rcParams['axes.unicode_minus'] = False
            print(f"已设置 Matplotlib 中文字体: {pf}")
            break
except Exception as e:
    print(f"设置中文字体失败: {e}")

# ==================== 基础数据结构 ====================

class Drone:
    """无人机类"""
    def __init__(self, drone_id: int, drone_type: str, endurance: str, 
                 capabilities: List[str], interference_resistance: str, cost: float):
        self.id = drone_id
        self.type = drone_type
        self.endurance = self._parse_endurance(endurance)  # 小时
        self.capabilities = capabilities
        self.interference_resistance = interference_resistance
        self.cost = cost
        self.resistance_level = int(interference_resistance[1])
    
    def _parse_endurance(self, endurance_str: str) -> float:
        """将续航时间字符串转换为小时"""
        if 'h' in endurance_str:
            hours_str = endurance_str.split('h')[0]
            minutes_str = endurance_str.split('h')[1].replace('min', '')
            return float(hours_str) + float(minutes_str)/60 if minutes_str else float(hours_str)
        return float(endurance_str)
    
    def __repr__(self):
        return f"Drone(id={self.id}, type={self.type}, endurance={self.endurance:.2f}h, cost={self.cost})"

class Task:
    """任务类"""
    def __init__(self, task_id: int, task_type: str, required_capabilities: List[str], 
                 required_time: str):
        self.id = task_id
        self.type = task_type
        self.required_capabilities = required_capabilities
        self.required_time = self._parse_task_time(required_time)  # 小时
        
        # 生成抗干扰等级要求（根据约束条件）
        if task_id == 1:
            self.required_resistance = "V2"
        elif task_id == 6:
            self.required_resistance = "V3"
        else:
            # 如果没有特殊要求，默认为V1
            self.required_resistance = "V1"
        
        self.resistance_level = int(self.required_resistance[1])
    
    def _parse_task_time(self, time_str: str) -> float:
        """将任务时间字符串转换为小时"""
        if 'h' in time_str:
            return float(time_str.replace('h', ''))
        return float(time_str)
    
    def __repr__(self):
        return f"Task(id={self.id}, type={self.type}, time={self.required_time}h)"

# ==================== 染色体编码类 ====================

class Chromosome:
    """染色体类（遵循文档中的编码方式）"""
    
    def __init__(self, task_sequence: List[int], drone_task_counts: List[int]):
        """
        初始化染色体
        
        Args:
            task_sequence: 前n位的任务分配与顺序段，长度为n
            drone_task_counts: 后m位的无人机任务数量段，长度为m
        """
        self.task_sequence = task_sequence  # 长度 = n
        self.drone_task_counts = drone_task_counts  # 长度 = m
        
        # 验证染色体
        self.is_valid = self._validate()
    
    def _validate(self) -> bool:
        """验证染色体的有效性"""
        n = len(self.task_sequence)
        m = len(self.drone_task_counts)
        
        # 检查任务序列是否为1到n的排列
        if sorted(self.task_sequence) != list(range(1, n + 1)):
            return False
        
        # 检查无人机任务数量段的和是否等于n
        if sum(self.drone_task_counts) != n:
            return False
        
        # 检查所有计数为非负
        if any(count < 0 for count in self.drone_task_counts):
            return False
        
        return True
    
    def decode(self) -> Dict[int, List[int]]:
        """解码染色体，返回每个无人机分配的任务序列"""
        n = len(self.task_sequence)
        m = len(self.drone_task_counts)
        
        # 根据无人机任务数量段分割任务序列
        assignments = {}
        task_idx = 0
        
        for drone_id in range(1, m + 1):
            task_count = self.drone_task_counts[drone_id - 1]
            if task_count > 0:
                # 获取该无人机分配的任务序列
                assigned_tasks = self.task_sequence[task_idx:task_idx + task_count]
                assignments[drone_id] = assigned_tasks
                task_idx += task_count
            else:
                assignments[drone_id] = []
        
        return assignments
    
    def copy(self):
        """创建染色体的深拷贝"""
        return Chromosome(
            task_sequence=self.task_sequence.copy(),
            drone_task_counts=self.drone_task_counts.copy()
        )
    
    def __repr__(self):
        # 按照文档格式显示：任务序列,无人机任务数量
        task_str = ''.join(str(t) for t in self.task_sequence)
        count_str = ''.join(str(c) for c in self.drone_task_counts)
        return f"染色体: {task_str}, {count_str}"

# ==================== 遗传算法核心 ====================

class UAVTaskAllocationGA:
    """无人机任务分配遗传算法（基础版，无大模型）"""
    
    def __init__(self):
        # 遗传算法参数
        self.population_size = 100
        self.max_generations = 500
        self.crossover_rate = 0.85
        self.mutation_rate = 0.20
        self.elitism_count = 5
        
        # 适应度函数权重
        self.alpha = 0.4    # 最大完成时间权重
        self.beta = 0.3     # 总花费权重
        self.gamma = 0.3    # 约束违反权重

        # 固定随机种子以确保结果可重复
        random.seed(42)
        np.random.seed(42)
        
        # 路径优化参数
        self.use_path_optimization = True
        
        # 数据存储
        self.drones = []
        self.tasks = []
        self.num_drones = 0
        self.num_tasks = 0
        
        # 航程矩阵（基于文档中的约束条件）
        self.travel_times = {}
        
        # 历史记录
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.best_solution = None
        self.best_fitness = -float('inf')
        
        # 执行统计
        self.execution_stats = {
            'total_time': 0,
            'generations_run': 0,
            'best_solution_found_at': 0
        }
    
    def get_user_input(self):
        """获取用户输入"""
        print("=" * 60)
        print("无人机集群任务分配遗传算法")
        print("=" * 60)
        
        # 询问是否使用示例数据
        use_example = input("是否使用示例数据？(y/n, 默认y): ").strip().lower()
        
        if use_example == 'n':
            try:
                m = int(input("请输入无人机总数 (m): "))
                n = int(input("请输入任务总数 (n): "))
                
                if m <= 0 or n <= 0:
                    print("数量必须为正整数，使用默认值：m=6, n=6")
                    m, n = 6, 6
                
                self._generate_random_data(m, n)
            except ValueError:
                print("输入无效，使用默认值：m=6, n=6")
                self._load_example_data()
        else:
            self._load_example_data()
        
        # 显示数据摘要
        print(f"\n数据加载完成:")
        print(f"  无人机数量: {self.num_drones}")
        print(f"  任务数量: {self.num_tasks}")
    
    def _load_example_data(self):
        """加载示例数据（基于文档）"""
        # 无人机集合（基于文档）
        self.drones = [
            Drone(1, '无人机类型1', '48h30min', ['侦察'], 'V1', 5),
            Drone(2, '无人机类型1', '46h45min', ['侦察', '打击'], 'V1', 4),
            Drone(3, '无人机类型1', '47h30min', ['侦察', '打击'], 'V1', 3),
            Drone(4, '无人机类型2', '60h15min', ['侦察', '电磁干扰'], 'V3', 6),
            Drone(5, '无人机类型2', '58h15min', ['侦察', '电磁干扰'], 'V3', 7),
            Drone(6, '无人机类型3', '50h45min', ['侦察', '打击', '电磁干扰'], 'V2', 8)
        ]
        
        # 任务集合（基于文档）
        self.tasks = [
            Task(1, '任务类型1', ['侦察'], '12h'),
            Task(2, '任务类型1', ['侦察'], '12h'),
            Task(3, '任务类型1', ['侦察'], '8h'),
            Task(4, '任务类型1', ['侦察'], '10h'),
            Task(5, '任务类型2', ['打击'], '1h'),
            Task(6, '任务类型3', ['侦察', '电磁干扰'], '24h')
        ]
        
        self.num_drones = len(self.drones)
        self.num_tasks = len(self.tasks)
        
        # 初始化航程矩阵（基于文档中的约束条件）
        self._initialize_travel_times()
    
    def _generate_random_data(self, m: int, n: int):
        """生成随机数据"""
        # 固定随机种子以确保可重复性
        np.random.seed(42)
        
        # 生成无人机
        self.drones = []
        drone_types = ['侦察型', '攻击型', '电子战型', '多功能型']
        capabilities_options = [['侦察'], ['打击'], ['电磁干扰'], 
                               ['侦察', '打击'], ['侦察', '电磁干扰'], 
                               ['侦察', '打击', '电磁干扰']]
        resistance_levels = ['V1', 'V2', 'V3']
        
        for i in range(1, m + 1):
            drone_type = np.random.choice(drone_types)
            endurance_hours = np.random.uniform(40, 70)
            endurance_str = f"{int(endurance_hours)}h{int((endurance_hours - int(endurance_hours)) * 60)}min"
            capabilities = random.choice(capabilities_options)
            resistance = np.random.choice(resistance_levels, p=[0.4, 0.3, 0.3])
            cost = np.random.uniform(3, 10)
            
            self.drones.append(Drone(i, drone_type, endurance_str, capabilities, resistance, cost))
        
        # 生成任务
        self.tasks = []
        task_types = ['侦察任务', '打击任务', '电子战任务', '混合任务']
        
        for i in range(1, n + 1):
            task_type = np.random.choice(task_types)
            
            # 基于任务类型确定所需能力
            if task_type == '侦察任务':
                required_capabilities = ['侦察']
                required_time = np.random.uniform(4, 15)
            elif task_type == '打击任务':
                required_capabilities = ['打击']
                required_time = np.random.uniform(0.5, 3)
            elif task_type == '电子战任务':
                required_capabilities = ['侦察', '电磁干扰']
                required_time = np.random.uniform(8, 30)
            else:  # 混合任务
                required_capabilities = random.choice([['侦察', '打击'], ['侦察', '电磁干扰']])
                required_time = np.random.uniform(10, 25)
            
            required_time_str = f"{required_time:.1f}h"
            self.tasks.append(Task(i, task_type, required_capabilities, required_time_str))
        
        self.num_drones = m
        self.num_tasks = n
        
        # 初始化航程矩阵（随机生成）
        self._initialize_random_travel_times()
    
    def _initialize_travel_times(self):
        """初始化航程矩阵（基于文档中的约束条件）"""
        # 基于文档中的约束条件
        # 任务之间的航程（小时）
        task_travel_times = {
            (1, 2): 4, (1, 3): 6, (1, 4): 4, (1, 5): 8, (1, 6): 7,
            (2, 3): 9, (2, 4): 2, (2, 5): 3, (2, 6): 4,
            (3, 4): 7, (3, 5): 5, (3, 6): 4,
            (4, 5): 3, (4, 6): 7,
            (5, 6): 3
        }
        
        # 使矩阵对称
        for (i, j), time in list(task_travel_times.items()):
            self.travel_times[(i, j)] = time
            self.travel_times[(j, i)] = time
        
        # 基地到任务的航程（假设为0，因为没有给出具体数据）
        for task in self.tasks:
            self.travel_times[('base', task.id)] = 0
            self.travel_times[(task.id, 'base')] = 0
        
        # 任务自身的航程为0
        for task in self.tasks:
            self.travel_times[(task.id, task.id)] = 0
        
        # 基地到基地的航程为0
        self.travel_times[('base', 'base')] = 0
    
    def _initialize_random_travel_times(self):
        """初始化随机航程矩阵"""
        # 生成任务之间的随机航程（0-10小时）
        for i in range(1, self.num_tasks + 1):
            for j in range(1, self.num_tasks + 1):
                if i == j:
                    self.travel_times[(i, j)] = 0
                else:
                    # 随机生成航程时间
                    time = np.random.uniform(0.5, 10)
                    self.travel_times[(i, j)] = time
        
        # 基地到任务的航程
        for task in self.tasks:
            self.travel_times[('base', task.id)] = np.random.uniform(0.5, 5)
            self.travel_times[(task.id, 'base')] = self.travel_times[('base', task.id)]
        
        # 基地到基地的航程为0
        self.travel_times[('base', 'base')] = 0
    
    # ==================== 遗传算法操作 ====================
    
    def _create_random_chromosome(self) -> Chromosome:
        """创建随机染色体"""
        # 步骤1: 创建1到n的随机排列作为任务序列
        task_sequence = list(range(1, self.num_tasks + 1))
        random.shuffle(task_sequence)
        
        # 步骤2: 创建无人机任务数量段
        # 需要生成m个非负整数，和为n
        drone_task_counts = []
        
        # 方法1: 使用随机分割点
        if self.num_tasks > 0:
            # 生成m-1个随机分割点
            split_points = sorted(random.sample(range(1, self.num_tasks), min(self.num_drones - 1, self.num_tasks - 1)))
            
            # 添加起点和终点
            split_points = [0] + split_points + [self.num_tasks]
            
            # 计算每个无人机分配的任务数量
            for i in range(len(split_points) - 1):
                count = split_points[i + 1] - split_points[i]
                drone_task_counts.append(count)
            
            # 如果无人机数量多于分割点数，剩余无人机分配0个任务
            while len(drone_task_counts) < self.num_drones:
                drone_task_counts.append(0)
        else:
            # 没有任务，所有无人机分配0个任务
            drone_task_counts = [0] * self.num_drones
        
        # 创建染色体
        chromosome = Chromosome(task_sequence, drone_task_counts)
        
        # 确保染色体有效
        if not chromosome.is_valid:
            # 如果无效，重新生成
            return self._create_random_chromosome()
        
        return chromosome
    
    def _initialize_population(self) -> List[Chromosome]:
        """初始化种群"""
        population = []
        for _ in range(self.population_size):
            population.append(self._create_random_chromosome())
        return population
    
    def _optimize_task_path(self, task_list: List[int]) -> List[int]:
        """优化任务执行路径（旅行商问题近似解）"""
        if len(task_list) <= 2:
            return task_list
        
        # 使用最近邻算法优化路径
        unvisited = set(task_list)
        optimized_path = []
        
        # 从基地开始
        current_location = 'base'
        
        while unvisited:
            # 找到距离当前位置最近的任务
            nearest_task = None
            min_distance = float('inf')
            
            for task_id in unvisited:
                distance = self.travel_times.get((current_location, task_id), float('inf'))
                if distance < min_distance:
                    min_distance = distance
                    nearest_task = task_id
            
            if nearest_task is None:
                break
            
            optimized_path.append(nearest_task)
            unvisited.remove(nearest_task)
            current_location = nearest_task
        
        return optimized_path
    
    def _calculate_completion_time(self, assignments: Dict[int, List[int]]) -> Tuple[float, float, int, List[str]]:
        """
        计算适应度函数所需的值
        
        Args:
            assignments: 解码后的任务分配 {无人机ID: [任务列表]}
        
        Returns:
            tuple: (C_max, total_cost, constraint_violations, violation_details)
        """
        drone_completion_times = []
        total_cost = 0
        constraint_violations = 0
        violation_details = []
        
        for drone_id, task_list in assignments.items():
            if not task_list:
                continue
            
            drone = self.drones[drone_id - 1]
            
            # 如果无人机有任务，计入成本
            total_cost += drone.cost
            
            # 优化任务执行路径
            if self.use_path_optimization:
                optimized_task_list = self._optimize_task_path(task_list)
            else:
                optimized_task_list = task_list
            
            # 计算该无人机的总时间
            total_time = 0
            current_location = 'base'
            
            for task_id in optimized_task_list:
                task = self.tasks[task_id - 1]
                
                # 飞行时间
                flight_key = (current_location, task_id)
                flight_time = self.travel_times.get(flight_key, 0)
                total_time += flight_time
                
                # 任务执行时间
                total_time += task.required_time
                
                # 检查能力约束
                if not all(cap in drone.capabilities for cap in task.required_capabilities):
                    constraint_violations += 1
                    violation_details.append(f"无人机{drone_id}无法执行任务{task_id}：能力不足")
                
                # 检查抗干扰约束
                if task_id == 1 and drone.resistance_level < 2:  # 任务1需要V2
                    constraint_violations += 1
                    violation_details.append(f"无人机{drone_id}抗干扰等级不足：{drone.interference_resistance} < V2")
                elif task_id == 6 and drone.resistance_level < 3:  # 任务6需要V3
                    constraint_violations += 1
                    violation_details.append(f"无人机{drone_id}抗干扰等级不足：{drone.interference_resistance} < V3")
                
                current_location = task_id
            
            # 返回基地时间
            return_key = (current_location, 'base')
            return_time = self.travel_times.get(return_key, 0)
            total_time += return_time
            
            # 检查续航约束
            if total_time > drone.endurance:
                constraint_violations += 1
                violation_details.append(f"无人机{drone_id}续航不足：需要{total_time:.2f}h > 续航{drone.endurance:.2f}h")
            
            drone_completion_times.append(total_time)
        
        # 最大完成时间
        C_max = max(drone_completion_times) if drone_completion_times else 0
        
        return C_max, total_cost, constraint_violations, violation_details
    
    def _fitness_function(self, chromosome: Chromosome) -> float:
        """计算适应度值"""
        # 解码染色体
        assignments = chromosome.decode()
        
        # 计算各项指标
        C_max, total_cost, constraint_violations, _ = self._calculate_completion_time(assignments)
        
        # 避免除以零
        denominator = (self.alpha * C_max + 
                      self.beta * total_cost + 
                      self.gamma * constraint_violations + 1e-10)
        
        fitness = 1.0 / denominator
        return fitness
    
    def _evaluate_population(self, population: List[Chromosome]) -> Tuple[List[float], List[Dict]]:
        """评估整个种群"""
        fitness_scores = []
        fitness_details = []
        
        for chrom in population:
            fitness = self._fitness_function(chrom)
            fitness_scores.append(fitness)
            
            # 计算详细信息
            assignments = chrom.decode()
            C_max, total_cost, constraint_violations, violation_details = self._calculate_completion_time(assignments)
            
            details = {
                'C_max': C_max,
                'total_cost': total_cost,
                'constraint_violations': constraint_violations,
                'assignments': assignments
            }
            fitness_details.append(details)
        
        return fitness_scores, fitness_details
    
    def _selection(self, population: List[Chromosome], fitness_scores: List[float]) -> List[Chromosome]:
        """选择操作（轮盘赌选择）"""
        # 计算总适应度
        total_fitness = sum(fitness_scores)
        
        if total_fitness == 0:
            # 如果所有适应度都为0，随机选择
            selected = random.choices(population, k=self.population_size - self.elitism_count)
        else:
            # 计算选择概率
            probabilities = [f / total_fitness for f in fitness_scores]
            selected_indices = np.random.choice(
                len(population), 
                size=self.population_size - self.elitism_count, 
                p=probabilities
            )
            selected = [population[i] for i in selected_indices]
        
        return selected
    
    def _crossover(self, parent1: Chromosome, parent2: Chromosome) -> Tuple[Chromosome, Chromosome]:
        """交叉操作"""
        if random.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()
        
        # 对任务序列段进行交叉（顺序交叉OX）
        child1_seq, child2_seq = self._order_crossover(parent1.task_sequence, parent2.task_sequence)
        
        # 对无人机任务数量段进行算术交叉
        child1_counts, child2_counts = self._arithmetic_crossover(parent1.drone_task_counts, parent2.drone_task_counts)
        
        # 创建子代染色体
        child1 = Chromosome(child1_seq, child1_counts)
        child2 = Chromosome(child2_seq, child2_counts)
        
        # 如果子代无效，返回父代
        if not child1.is_valid or not child2.is_valid:
            return parent1.copy(), parent2.copy()
        
        return child1, child2
    
    def _order_crossover(self, seq1: List[int], seq2: List[int]) -> Tuple[List[int], List[int]]:
        """顺序交叉（OX）"""
        n = len(seq1)
        
        # 选择两个交叉点
        point1 = random.randint(0, n - 2)
        point2 = random.randint(point1 + 1, n - 1)
        
        # 创建子代
        child1 = [-1] * n
        child2 = [-1] * n
        
        # 复制中间段
        child1[point1:point2] = seq1[point1:point2]
        child2[point1:point2] = seq2[point1:point2]
        
        # 填充剩余位置
        self._fill_remaining_ox(child1, seq2, point1, point2)
        self._fill_remaining_ox(child2, seq1, point1, point2)
        
        return child1, child2
    
    def _fill_remaining_ox(self, child: List[int], parent: List[int], point1: int, point2: int):
        """填充顺序交叉的剩余位置"""
        n = len(child)
        parent_index = point2
        child_index = point2
        
        # 收集已经使用的元素
        used = set(child[point1:point2])
        
        while child_index % n != point1:
            if child[child_index % n] == -1:
                # 找到父代中未使用的下一个元素
                while parent[parent_index % n] in used:
                    parent_index += 1
                
                child[child_index % n] = parent[parent_index % n]
                used.add(parent[parent_index % n])
                parent_index += 1
            
            child_index += 1
    
    def _arithmetic_crossover(self, counts1: List[int], counts2: List[int]) -> Tuple[List[int], List[int]]:
        """算术交叉（用于无人机任务数量段）"""
        m = len(counts1)
        
        # 生成随机权重
        alpha = random.random()
        
        child1_counts = []
        child2_counts = []
        
        for i in range(m):
            # 线性组合
            val1 = int(alpha * counts1[i] + (1 - alpha) * counts2[i])
            val2 = int(alpha * counts2[i] + (1 - alpha) * counts1[i])
            
            child1_counts.append(val1)
            child2_counts.append(val2)
        
        # 调整以确保和为n
        child1_counts = self._adjust_counts(child1_counts)
        child2_counts = self._adjust_counts(child2_counts)
        
        return child1_counts, child2_counts
    
    def _adjust_counts(self, counts: List[int]) -> List[int]:
        """调整无人机任务数量段，确保和为n且非负"""
        total = sum(counts)
        diff = self.num_tasks - total
        
        if diff == 0:
            # 已经是正确的和，确保非负
            return [max(0, c) for c in counts]
        
        # 调整以匹配正确的和
        adjusted = counts.copy()
        
        if diff > 0:
            # 需要增加计数
            for _ in range(diff):
                # 随机选择一个位置增加
                idx = random.randint(0, len(adjusted) - 1)
                adjusted[idx] += 1
        else:
            # 需要减少计数
            for _ in range(-diff):
                # 随机选择一个正计数的位置减少
                positive_indices = [i for i, c in enumerate(adjusted) if c > 0]
                if not positive_indices:
                    break
                idx = random.choice(positive_indices)
                adjusted[idx] = max(0, adjusted[idx] - 1)
        
        # 确保非负
        adjusted = [max(0, c) for c in adjusted]
        
        # 如果和仍然不正确，递归调整
        if sum(adjusted) != self.num_tasks:
            return self._adjust_counts(adjusted)
        
        return adjusted
    
    def _mutation(self, chromosome: Chromosome) -> Chromosome:
        """变异操作"""
        mutated = chromosome.copy()
        
        # 变异类型1: 交换任务序列中的两个位置
        if random.random() < self.mutation_rate:
            i, j = random.sample(range(self.num_tasks), 2)
            mutated.task_sequence[i], mutated.task_sequence[j] = mutated.task_sequence[j], mutated.task_sequence[i]
        
        # 变异类型2: 调整无人机任务数量段
        if random.random() < self.mutation_rate and self.num_drones >= 2:
            # 随机选择两个无人机，从一个转移一个任务到另一个
            drone1 = random.randint(0, self.num_drones - 1)
            drone2 = random.randint(0, self.num_drones - 1)
            
            while drone1 == drone2:
                drone2 = random.randint(0, self.num_drones - 1)
            
            if mutated.drone_task_counts[drone1] > 0:
                mutated.drone_task_counts[drone1] -= 1
                mutated.drone_task_counts[drone2] += 1
        
        # 确保染色体仍然有效
        if not mutated.is_valid:
            # 如果无效，返回原始染色体
            return chromosome.copy()
        
        return mutated
    
    def _apply_elitism(self, population: List[Chromosome], 
                      fitness_scores: List[float]) -> List[Chromosome]:
        """应用精英保留策略"""
        if self.elitism_count <= 0:
            return []
        
        # 选择适应度最高的个体
        elite_indices = np.argsort(fitness_scores)[-self.elitism_count:]
        elites = [population[i].copy() for i in elite_indices]
        
        return elites
    
    def run(self):
        """运行遗传算法"""
        print("\n" + "="*60)
        print("开始运行遗传算法...")
        print("="*60)
        
        start_time = time.time()
        
        # 步骤1: 设定染色体编码方式，以及任务参数与约束条件（已初始化）
        print("步骤1: 染色体编码方式已设定，任务参数与约束条件已加载")
        
        # 步骤2: 生成初始种群
        print("步骤2: 生成初始种群...")
        population = self._initialize_population()
        
        # 主循环
        for generation in range(1, self.max_generations + 1):
            print(f"\n--- 第 {generation} 代 ---")
            
            # 步骤3: 计算评估种群中每个个体的适应度
            print("步骤3: 计算适应度...")
            fitness_scores, fitness_details = self._evaluate_population(population)
            
            # 步骤4: 寻找当前种群中的最优个体
            best_idx = np.argmax(fitness_scores)
            current_best = population[best_idx]
            current_best_fitness = fitness_scores[best_idx]
            current_best_details = fitness_details[best_idx]
            
            # 更新全局最优
            if current_best_fitness > self.best_fitness:
                self.best_fitness = current_best_fitness
                self.best_solution = current_best.copy()
                self.execution_stats['best_solution_found_at'] = generation
                print(f"新的最优适应度: {self.best_fitness:.6f}")
            
            # 记录历史
            self.best_fitness_history.append(self.best_fitness)
            self.avg_fitness_history.append(np.mean(fitness_scores))
            
            # 步骤4: 判断是否达到最优值或者满足最大迭代次数
            if generation >= self.max_generations:
                print(f"达到最大迭代次数: {self.max_generations}")
                break
            
            # 检查是否收敛（连续50代没有改进）
            if generation > 50:
                recent_improvement = max(self.best_fitness_history[-50:]) - min(self.best_fitness_history[-50:])
                if recent_improvement < 1e-6:
                    print(f"连续50代没有改进，提前终止")
                    break
            
            # 步骤5: 保留当前种群最优个体到子代中
            print("步骤5: 保留精英个体...")
            elites = self._apply_elitism(population, fitness_scores)
            
            # 初始子代种群 = 精英
            offspring_population = elites
            
            # 步骤6-11: 选择、交叉、变异生成足够子代
            print("步骤6-11: 选择、交叉、变异生成子代...")
            while len(offspring_population) < self.population_size:
                # 选择父代
                selected_parents = self._selection(population, fitness_scores)
                
                # 随机配对进行交叉
                for i in range(0, len(selected_parents) - 1, 2):
                    if len(offspring_population) >= self.population_size:
                        break
                    
                    parent1 = selected_parents[i]
                    parent2 = selected_parents[i + 1]
                    
                    # 交叉
                    child1, child2 = self._crossover(parent1, parent2)
                    
                    # 变异
                    child1 = self._mutation(child1)
                    child2 = self._mutation(child2)
                    
                    offspring_population.extend([child1, child2])
            
            # 确保种群大小正确
            population = offspring_population[:self.population_size]
            
            # 每50代显示进度
            if generation % 50 == 0:
                self._print_progress(generation, current_best, current_best_details)
        
        # 记录执行时间
        self.execution_stats['total_time'] = time.time() - start_time
        self.execution_stats['generations_run'] = generation
        
        # 步骤12: 输出种群中的最优个体
        print("\n" + "="*60)
        print("算法完成！输出最优解")
        print("="*60)
        
        if self.best_solution:
            self._print_final_results()
            self.visualize_results()
            # 生成任务分配甘特图
            self.plot_allocation_gantt()
            self._save_results_to_file()
        else:
            print("未找到有效解")
    
    def _print_progress(self, generation: int, best_chromosome: Chromosome, best_details: Dict):
        """打印进度信息"""
        print(f"\n[进度] 第 {generation} 代:")
        print(f"  最佳适应度: {self.best_fitness:.6f}")
        print(f"  平均适应度: {self.avg_fitness_history[-1]:.6f}")
        print(f"  最大完成时间: {best_details['C_max']:.2f} 小时")
        print(f"  总花费: {best_details['total_cost']:.2f}")
        print(f"  约束违反数: {best_details['constraint_violations']}")
        
        # 显示当前最佳染色体的编码
        print(f"  当前最佳染色体: {best_chromosome}")
    
    def _print_final_results(self):
        """打印最终结果"""
        if not self.best_solution:
            print("没有找到有效解")
            return
        
        # 解码最优染色体
        assignments = self.best_solution.decode()
        
        # 计算详细指标
        C_max, total_cost, constraint_violations, violation_details = self._calculate_completion_time(assignments)
        
        print(f"最优适应度: {self.best_fitness:.6f}")
        print(f"最大完成时间(C_max): {C_max:.2f} 小时")
        print(f"总花费: {total_cost:.2f}")
        print(f"约束违反数: {constraint_violations}")
        
        if constraint_violations > 0 and violation_details:
            print("约束违反详情:")
            for i, violation in enumerate(violation_details[:5]):  # 只显示前5个
                print(f"  {i+1}. {violation}")
            if len(violation_details) > 5:
                print(f"  ... 还有 {len(violation_details) - 5} 个违反")
        
        print(f"\n最优染色体编码: {self.best_solution}")
        
        print("\n详细任务分配方案:")
        for drone_id, task_list in assignments.items():
            if task_list:
                drone = self.drones[drone_id - 1]
                print(f"  无人机{drone_id} ({drone.type}):")
                print(f"    能力: {', '.join(drone.capabilities)}")
                print(f"    抗干扰等级: {drone.interference_resistance}")
                print(f"    续航: {drone.endurance:.2f}小时")
                print(f"    成本: {drone.cost}")
                print(f"    分配任务: {task_list}")
                print(f"    任务数: {len(task_list)}")
                
                # 计算该无人机的总时间
                if self.use_path_optimization:
                    optimized_list = self._optimize_task_path(task_list)
                else:
                    optimized_list = task_list
                
                total_time = 0
                current_location = 'base'
                
                for task_id in optimized_list:
                    task = self.tasks[task_id - 1]
                    flight_time = self.travel_times.get((current_location, task_id), 0)
                    total_time += flight_time + task.required_time
                    current_location = task_id
                
                # 返回基地时间
                return_time = self.travel_times.get((current_location, 'base'), 0)
                total_time += return_time
                
                print(f"    总执行时间: {total_time:.2f}小时")
                print()
        
        print("\n执行统计:")
        print(f"  总运行时间: {self.execution_stats['total_time']:.2f}秒")
        print(f"  运行代数: {self.execution_stats['generations_run']}")
        print(f"  最优解在第 {self.execution_stats['best_solution_found_at']} 代找到")
    
    def visualize_results(self):
        """可视化结果：保存到 results/ 并尝试显示窗口。"""
        # 确保保存目录存在
        results_dir = 'results'
        os.makedirs(results_dir, exist_ok=True)

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('无人机集群任务分配遗传算法结果', fontsize=16)
        
        # 1. 适应度收敛曲线
        ax1 = axes[0, 0]
        if self.best_fitness_history:
            generations = range(1, len(self.best_fitness_history) + 1)
            ax1.plot(generations, self.best_fitness_history, 'b-', 
                    label='最佳适应度', linewidth=2)
            ax1.plot(generations, self.avg_fitness_history, 'r--', 
                    label='平均适应度', alpha=0.7)
            ax1.set_xlabel('迭代次数')
            ax1.set_ylabel('适应度')
            ax1.set_title('适应度收敛曲线')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        
        # 2. 任务分配柱状图
        ax2 = axes[0, 1]
        if self.best_solution:
            assignments = self.best_solution.decode()
            
            # 统计每个无人机分配的任务数
            drone_ids = list(range(1, self.num_drones + 1))
            task_counts = [len(assignments.get(drone_id, [])) for drone_id in drone_ids]
            
            colors = plt.cm.Set3(np.linspace(0, 1, len(drone_ids)))
            bars = ax2.bar(drone_ids, task_counts, color=colors)
            ax2.set_xlabel('无人机编号')
            ax2.set_ylabel('分配任务数')
            ax2.set_title('无人机任务分配情况')
            
            # 在柱状图上显示数值
            for bar, count in zip(bars, task_counts):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{count}', ha='center', va='bottom')
        
        # 3. 性能指标对比
        ax3 = axes[0, 2]
        if self.best_solution:
            assignments = self.best_solution.decode()
            C_max, total_cost, constraint_violations, _ = self._calculate_completion_time(assignments)
            
            metrics = ['最大完成时间', '总花费', '约束违反']
            values = [C_max, total_cost, constraint_violations]
            
            colors = ['red', 'blue', 'green']
            bars = ax3.bar(metrics, values, color=colors, alpha=0.7)
            ax3.set_ylabel('数值')
            ax3.set_title('最优解性能指标')
            
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.2f}' if isinstance(value, float) else f'{value}',
                        ha='center', va='bottom')
        
        # 4. 无人机能力利用率
        ax4 = axes[1, 0]
        if self.best_solution:
            assignments = self.best_solution.decode()
            
            # 统计每种能力的利用率
            all_capabilities = set()
            for drone in self.drones:
                all_capabilities.update(drone.capabilities)
            
            capability_usage = {cap: 0 for cap in all_capabilities}
            total_tasks = 0
            
            for drone_id, task_list in assignments.items():
                if task_list:
                    drone = self.drones[drone_id - 1]
                    for task_id in task_list:
                        task = self.tasks[task_id - 1]
                        for cap in task.required_capabilities:
                            if cap in drone.capabilities:
                                capability_usage[cap] += 1
                        total_tasks += 1
            
            # 计算利用率百分比
            if total_tasks > 0:
                capabilities = list(capability_usage.keys())
                usage_rates = [capability_usage[cap] / total_tasks * 100 for cap in capabilities]
                
                colors = plt.cm.Paired(np.linspace(0, 1, len(capabilities)))
                bars = ax4.bar(capabilities, usage_rates, color=colors)
                ax4.set_xlabel('能力类型')
                ax4.set_ylabel('利用率 (%)')
                ax4.set_title('无人机能力利用率')
                ax4.set_ylim([0, 110])
                
                for bar, rate in zip(bars, usage_rates):
                    height = bar.get_height()
                    ax4.text(bar.get_x() + bar.get_width()/2., height,
                            f'{rate:.1f}%', ha='center', va='bottom')
        
        # 5. 约束违反历史
        ax5 = axes[1, 1]
        if self.best_fitness_history:
            # 估计约束违反数（基于适应度）
            # 注意：这里只是估计，实际需要记录每代的约束违反数
            generations = range(1, len(self.best_fitness_history) + 1)
            
            # 使用一个简单的模型来估计约束违反数
            # 假设适应度越高，约束违反数越少
            estimated_violations = [100 * (1 - fitness/max(self.best_fitness_history)) 
                                  for fitness in self.best_fitness_history]
            
            ax5.plot(generations, estimated_violations, 'g-', alpha=0.7)
            ax5.set_xlabel('迭代次数')
            ax5.set_ylabel('估计约束违反数')
            ax5.set_title('约束违反收敛情况')
            ax5.grid(True, alpha=0.3)
        
        # 6. 算法参数展示
        ax6 = axes[1, 2]
        ax6.axis('off')
        
        param_text = f"算法参数:\n"
        param_text += f"  种群大小: {self.population_size}\n"
        param_text += f"  最大代数: {self.max_generations}\n"
        param_text += f"  交叉率: {self.crossover_rate}\n"
        param_text += f"  变异率: {self.mutation_rate}\n"
        param_text += f"  精英保留数: {self.elitism_count}\n"
        param_text += f"\n适应度权重:\n"
        param_text += f"  时间权重(α): {self.alpha}\n"
        param_text += f"  成本权重(β): {self.beta}\n"
        param_text += f"  约束权重(γ): {self.gamma}\n"
        param_text += f"\n路径优化: {'启用' if self.use_path_optimization else '禁用'}"
        
        ax6.text(0.1, 0.95, param_text, transform=ax6.transAxes, 
                verticalalignment='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()

        # 使用时间戳避免覆盖，保存到 results 目录
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        out_path = os.path.join(results_dir, f'uav_task_allocation_results_{timestamp}.png')
        try:
            fig.savefig(out_path, dpi=300, bbox_inches='tight')
            print(f"已保存可视化图片: {out_path}")
        except Exception as e:
            print(f"保存图片失败: {e}")

        # 尝试显示图形（有 GUI 时有效），并确保关闭以释放内存
        try:
            # 小暂停促使某些后端渲染
            plt.pause(0.001)
            plt.show(block=True)
        except Exception:
            print("无法弹出显示窗口（可能为无头环境），图片已保存到 results/。")
        finally:
            plt.close(fig)
    
    def _save_results_to_file(self):
        """保存结果到文件"""
        if not self.best_solution:
            return
        
        # 解码最优染色体
        assignments = self.best_solution.decode()
        C_max, total_cost, constraint_violations, violation_details = self._calculate_completion_time(assignments)
        
        result = {
            'algorithm': 'Genetic Algorithm for UAV Task Allocation',
            'parameters': {
                'population_size': self.population_size,
                'max_generations': self.max_generations,
                'crossover_rate': self.crossover_rate,
                'mutation_rate': self.mutation_rate,
                'elitism_count': self.elitism_count,
                'fitness_weights': {
                    'alpha': self.alpha,
                    'beta': self.beta,
                    'gamma': self.gamma
                },
                'path_optimization': self.use_path_optimization
            },
            'problem_size': {
                'num_drones': self.num_drones,
                'num_tasks': self.num_tasks
            },
            'best_solution': {
                'chromosome': {
                    'task_sequence': self.best_solution.task_sequence,
                    'drone_task_counts': self.best_solution.drone_task_counts
                },
                'fitness': self.best_fitness,
                'performance_metrics': {
                    'C_max': C_max,
                    'total_cost': total_cost,
                    'constraint_violations': constraint_violations
                }
            },
            'execution_stats': self.execution_stats,
            'task_assignments': {}
        }
        
        # 添加详细的任务分配
        for drone_id, task_list in assignments.items():
            if task_list:
                drone = self.drones[drone_id - 1]
                result['task_assignments'][f'drone_{drone_id}'] = {
                    'drone_info': {
                        'id': drone.id,
                        'type': drone.type,
                        'endurance': drone.endurance,
                        'capabilities': drone.capabilities,
                        'interference_resistance': drone.interference_resistance,
                        'cost': drone.cost
                    },
                    'assigned_tasks': task_list,
                    'task_count': len(task_list)
                }
        
        # 保存到JSON文件
        with open('uav_task_allocation_result.json', 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        print(f"\n结果已保存到 'uav_task_allocation_result.json'")
        
        # 保存为文本文件
        with open('uav_task_allocation_result.txt', 'w', encoding='utf-8') as f:
            f.write("无人机集群任务分配结果\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"算法: 遗传算法（无大模型）\n")
            f.write(f"运行时间: {self.execution_stats['total_time']:.2f}秒\n")
            f.write(f"总代数: {self.execution_stats['generations_run']}\n")
            f.write(f"最优解在第 {self.execution_stats['best_solution_found_at']} 代找到\n\n")
            
            f.write("最优解性能指标:\n")
            f.write(f"  适应度: {self.best_fitness:.6f}\n")
            f.write(f"  最大完成时间(C_max): {C_max:.2f}小时\n")
            f.write(f"  总花费: {total_cost:.2f}\n")
            f.write(f"  约束违反数: {constraint_violations}\n\n")
            
            f.write("最优染色体编码:\n")
            task_str = ''.join(str(t) for t in self.best_solution.task_sequence)
            count_str = ''.join(str(c) for c in self.best_solution.drone_task_counts)
            f.write(f"  {task_str}, {count_str}\n\n")
            
            f.write("详细任务分配:\n")
            for drone_id, task_list in assignments.items():
                if task_list:
                    f.write(f"  无人机{drone_id}: {task_list}\n")
        
        print(f"文本结果已保存到 'uav_task_allocation_result.txt'")

    def plot_allocation_gantt(self, save_dir: str = 'results'):
        """生成任务分配甘特图（每架无人机的任务时间线示意图），并保存到 results/。"""
        if not self.best_solution:
            print("没有最优解，无法生成甘特图")
            return

        os.makedirs(save_dir, exist_ok=True)
        assignments = self.best_solution.decode()

        # 构建甘特图数据： (drone_id, task_id, start, duration)
        gantt_data = []
        for drone_id, task_list in assignments.items():
            current_time = 0.0
            current_loc = 'base'
            if not task_list:
                # 空闲条表示0长度
                gantt_data.append((drone_id, None, 0.0, 0.0))
                continue

            # 如果启用路径优化，使用优化路径
            if self.use_path_optimization:
                optimized = self._optimize_task_path(task_list)
            else:
                optimized = task_list

            for task_id in optimized:
                # 飞行时间到达该任务
                flight = self.travel_times.get((current_loc, task_id), 0)
                start_time = current_time + flight
                task = self.tasks[task_id - 1]
                duration = task.required_time

                gantt_data.append((drone_id, task_id, start_time, duration))

                # 更新当前时间与位置
                current_time = start_time + duration
                current_loc = task_id

            # 返回基地时间（可视化可选，不作为任务块）

        # 绘制甘特图
        try:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(10, 1 + 0.6 * self.num_drones))

            # y位置为无人机索引
            drone_ids = sorted({d for d, t, s, dur in gantt_data if d is not None})
            y_pos = {drone_id: i for i, drone_id in enumerate(drone_ids)}

            colors = plt.cm.tab20(np.linspace(0, 1, max(3, len(self.tasks))))

            for entry in gantt_data:
                drone_id, task_id, start, duration = entry
                y = y_pos[drone_id]
                if task_id is None or duration == 0:
                    # 绘制空闲小标记
                    ax.broken_barh([(0, 0.01)], (y - 0.3, 0.6), facecolors=('lightgrey',))
                else:
                    color = colors[(task_id - 1) % len(colors)]
                    ax.broken_barh([(start, duration)], (y - 0.3, 0.6), facecolors=(color,))
                    ax.text(start + duration/2, y, str(task_id), ha='center', va='center', color='white', fontsize=9)

            ax.set_yticks([y_pos[d] for d in drone_ids])
            ax.set_yticklabels([f"无人机{d}" for d in drone_ids])
            ax.set_xlabel('时间 (小时)')
            ax.set_title('任务分配甘特图')
            ax.grid(True, axis='x', alpha=0.3)

            plt.tight_layout()
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            out_file = os.path.join(save_dir, f'uav_task_allocation_gantt_{timestamp}.png')
            fig.savefig(out_file, dpi=300, bbox_inches='tight')
            plt.close(fig)
            print(f"已保存甘特图: {out_file}")
        except Exception as e:
            print(f"生成甘特图失败: {e}")

# ==================== 主程序 ====================

def main():
    """主函数"""
    print("无人机集群任务分配遗传算法（基础版）")
    print("="*60)
    print("说明: 本程序实现基础的遗传算法，不使用大语言模型。")
    print("严格按照文档中的染色体编码方式和约束条件实现。")
    print("="*60)
    
    # 创建遗传算法实例
    ga = UAVTaskAllocationGA()
    
    # 获取用户输入
    ga.get_user_input()
    
    # 运行遗传算法
    ga.run()
    
    print("\n程序执行完成!")

if __name__ == "__main__":
    main()