import jsonlines
import os


def write_lines(file_path, objects):
    with jsonlines.open(file_path, mode='w') as writer:
        for obj in objects:
            writer.write(obj)


def write_obj(file_path, obj):
    with jsonlines.open(file_path, mode='a') as writer:
        writer.write(obj)


def ensure_directory_exists(path):
    if os.path.isfile(path):
        directory = os.path.dirname(path)
    else:
        directory = path

    # 检查目录是否存在
    if not os.path.exists(directory):
        os.makedirs(directory)
