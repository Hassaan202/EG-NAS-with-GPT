import ast
import numpy as np
import ollama
from ollama import ChatResponse
from typing import List, Tuple, Optional


PRIMITIVES = {
    'avg_pool_3x3': 0,
    'max_pool_3x3': 1,
    'skip_connect': 2,
    'sep_conv_3x3': 3,
    'sep_conv_5x5': 4,
    'dil_conv_3x3': 5,
    'dil_conv_5x5': 6
}

architectures = [
    "Normal: [('sep_conv_3x3', '0'), ('sep_conv_3x3', '1'), ('sep_conv_3x3', '0'), ('sep_conv_3x3', '1'), ('sep_conv_5x5', '1'), ('sep_conv_3x3', '0'), ('sep_conv_3x3', '1'), ('sep_conv_5x5', '2')]\nReduce: [('sep_conv_5x5', '0'), ('max_pool_3x3', '1'), ('max_pool_3x3', '0'), ('dil_conv_5x5', '2'), ('sep_conv_3x3', '0'), ('sep_conv_3x3', '1'), ('sep_conv_5x5', '1'), ('sep_conv_5x5', '0')]"
    ,
    "Normal: [('dil_conv_5x5', '0'), ('sep_conv_3x3', '1'), ('sep_conv_3x3', '0'), ('dil_conv_5x5', '2'), ('dil_conv_3x3', '0'), ('dil_conv_5x5', '1'), ('sep_conv_5x5', '4'), ('dil_conv_3x3', '0')]\nReduce: [('sep_conv_5x5', '0'), ('sep_conv_5x5', '1'), ('sep_conv_5x5', '0'), ('sep_conv_5x5', '2'), ('sep_conv_3x3', '0'), ('sep_conv_3x3', '1'), ('sep_conv_3x3', '0'), ('sep_conv_3x3', '3')]"
    ,
    "Normal: [('sep_conv_3x3', '1'), ('sep_conv_3x3', '0'), ('sep_conv_3x3', '0'), ('sep_conv_5x5', '1'), ('sep_conv_3x3', '1'), ('sep_conv_5x5', '0'), ('sep_conv_3x3', '1'), ('sep_conv_5x5', '0')]\nReduce: [('sep_conv_3x3', '1'), ('sep_conv_5x5', '0'), ('dil_conv_5x5', '2'), ('sep_conv_5x5', '0'), ('sep_conv_5x5', '3'), ('dil_conv_5x5', '2'), ('sep_conv_5x5', '3'), ('dil_conv_5x5', '2')]"
    ,
    "Normal: [('sep_conv_3x3', '0'), ('sep_conv_3x3', '1'), ('sep_conv_3x3', '0'), ('sep_conv_3x3', '1'), ('sep_conv_3x3', '0'), ('sep_conv_3x3', '1'), ('sep_conv_3x3', '0'), ('sep_conv_5x5', '1')]\nReduce: [('sep_conv_5x5', '1'), ('sep_conv_5x5', '0'), ('dil_conv_5x5', '1'), ('sep_conv_5x5', '0'), ('dil_conv_5x5', '1'), ('sep_conv_5x5', '0'), ('sep_conv_5x5', '1'), ('dil_conv_5x5', '4')]"
    ,
    "Normal: [('sep_conv_3x3', '0'), ('sep_conv_3x3', '1'), ('sep_conv_3x3', '0'), ('skip_connect', '2'), ('sep_conv_3x3', '0'), ('sep_conv_3x3', '1'), ('sep_conv_3x3', '1'), ('sep_conv_3x3', '0')]\nReduce: [('max_pool_3x3', '1'), ('sep_conv_3x3', '0'), ('max_pool_3x3', '1'), ('skip_connect', '2'), ('dil_conv_5x5', '2'), ('sep_conv_3x3', '0'), ('sep_conv_3x3', '0'), ('dil_conv_5x5', '2')]"
]

input_node_to_edge_mapping = {
    2: {
        0: 0,
        1: 1
    },

    3: {
        0: 2,
        1: 3,
        2: 4
    },

    4: {
        0: 5,
        1: 6,
        2: 7,
        3: 8
    },

    5: {
        0: 9,
        1: 10,
        2: 11,
        3: 12,
        4: 13
    }
}


def _parse_architecture_str(arch: str):
    parts = arch.strip().splitlines()
    if len(parts) < 2 or "Normal:" not in parts[0] or "Reduce:" not in parts[1]:
        return None, None

    try:
        normal_str = parts[0].split("Normal:", 1)[1].strip()
        reduce_str = parts[1].split("Reduce:", 1)[1].strip()
        normal_list = [(op, int(idx)) for op, idx in ast.literal_eval(normal_str)]
        reduce_list = [(op, int(idx)) for op, idx in ast.literal_eval(reduce_str)]
    except Exception:
        return None, None

    return normal_list, reduce_list


def _verify_cell(cell, primitives, idx_map):
    if len(cell) != 8:
        return False

    curr_node, pair_idx, pair_inputs = 2, 0, []
    for op, idx in cell:
        if op not in primitives:
            return False
        if idx not in idx_map[curr_node]:
            return False

        pair_inputs.append(idx)
        pair_idx += 1

        if pair_idx == 2:
            if pair_inputs[0] == pair_inputs[1]:
                return False
            curr_node += 1
            pair_idx, pair_inputs = 0, []

    return curr_node == 6


def verify_arch(arch: str) -> bool:
    normal_list, reduce_list = _parse_architecture_str(arch)
    if not normal_list or not reduce_list:
        return False
    if not _verify_cell(normal_list, PRIMITIVES, input_node_to_edge_mapping):
        return False
    if not _verify_cell(reduce_list, PRIMITIVES, input_node_to_edge_mapping):
        return False
    return True



def generate_architectures(num_samples):
    model = "first-model"
    prompt = "Generate a PC-DARTS style architecture given log edges."
    messages = [{'role': 'user', 'content': prompt}]

    valid_archs = []

    while len(valid_archs) < num_samples:
        response: ChatResponse = ollama.chat(model=model, messages=messages)
        cand = response.message.content

        is_valid = verify_arch(cand)
        if is_valid:
            valid_archs.append(cand)

    return valid_archs


def change_format(arch_list):
    new_arch_list = []

    for arch in arch_list:
        arch_parts = arch.split("\n")

        normal_str = arch_parts[0].replace("Normal:", "").strip()
        normal_list = ast.literal_eval(normal_str)
        normal_list = [(op, int(idx)) for op, idx in normal_list]

        reduce_str = arch_parts[1].replace("Reduce:", "").strip()
        reduce_list = ast.literal_eval(reduce_str)
        reduce_list = [(op, int(idx)) for op, idx in reduce_list]

        new_arch_list.append((normal_list, reduce_list))
    return new_arch_list


def produce_arrays(processed_arch_list):
    numEdges = 14
    numOps = 7
    final_arrays = []

    for i, (normal, reduce) in enumerate(processed_arch_list):
        curr_arr = np.zeros((2, numEdges, numOps))

        curr_node = 2
        counter = 0
        for (op, idx) in normal:
            edge_num = input_node_to_edge_mapping[curr_node][idx]
            op_index = PRIMITIVES[op]
            curr_arr[0][edge_num][op_index] = 1

            counter += 1
            if counter == 2:
                curr_node += 1
                counter = 0

        curr_node = 2
        counter = 0
        for (op, idx) in reduce:
            edge_num = input_node_to_edge_mapping[curr_node][idx]
            op_index = PRIMITIVES[op]
            curr_arr[1][edge_num][op_index] = 1

            counter += 1
            if counter == 2:
                curr_node += 1
                counter = 0

        final_arrays.append(curr_arr.reshape(-1))

    return final_arrays


def get_dart_matrices(num_samples):
    llm_output = generate_architectures(5)
    arch_list = change_format(llm_output)
    final_arrays = produce_arrays(arch_list)

    return final_arrays


def main():
    llm_output = generate_architectures(5)

    arch_list = change_format(llm_output)

    for arch in arch_list:
        normal, reduce = arch
        print(normal)
        print(reduce)

    final_arrays = produce_arrays(arch_list)

    for arr in final_arrays:
        print(arr)


if __name__ == "__main__":
    main()