import os
import xml.etree.ElementTree as ET

# 旧标注名称 -> 新映射ID
class_map = {
    "blue_cone": 0,         # BLUE
    "red_cone": 1,          # RED
    "big_yellow_cone": 2,   # YELLOW_BIG
    "small_yellow_cone": 3, # YELLOW_SMALL
    "big_red_cone": 1,      # RED (merged)
    "red_big_cone": 1,      # RED (alias)
}

def convert(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[2]) / 2.0 - 1
    y = (box[1] + box[3]) / 2.0 - 1
    w = box[2] - box[0]
    h = box[3] - box[1]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)

def convert_annotation(xml_file, txt_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    with open(txt_file, 'w') as out_file:
        for obj in root.iter('object'):
            cls = obj.find('name').text
            if cls not in class_map:
                continue
            cls_id = class_map[cls]
            xmlbox = obj.find('bndbox')
            b = (float(xmlbox.find('xmin').text), float(xmlbox.find('ymin').text), 
                 float(xmlbox.find('xmax').text), float(xmlbox.find('ymax').text))
            bb = convert((w, h), b)
            out_file.write(f"{cls_id} " + " ".join([str(a) for a in bb]) + '\n')

def main():
    splits = ["train", "val"]
    for split in splits:
        xml_dir = f"./labels/XML/{split}"
        txt_dir = f"./labels/TXT/{split}"
        if not os.path.exists(xml_dir):
            continue
        os.makedirs(txt_dir, exist_ok=True)

        for xml_file in os.listdir(xml_dir):
            if xml_file.endswith(".xml"):
                xml_path = os.path.join(xml_dir, xml_file)
                txt_path = os.path.join(txt_dir, xml_file.replace(".xml", ".txt"))
                convert_annotation(xml_path, txt_path)

    print("转换完成（XML -> TXT，按新映射）！")


if __name__ == "__main__":
    main()
