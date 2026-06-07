"""
将 incoming.xlsx 的每个 sheet 转换为目标格式（参考三氟乙醇精馏7_01-8_13.xlsx）

转换规则：
1. 合并两行表头为单行，"取样结果"子列展开为 取样结果_0.93 / 取样结果_TFE 等
2. 去掉"备注"列
3. 时间列格式统一为 HH:MM:SS（如 17.10 → 17:10:00）
4. 回流比格式统一为 HH:MM:SS
5. 跳过回流比为"关"的行
6. 跳过取样结果_TFE为空的行
7. 去掉全空行

用法：
  python convert_excel.py incoming.xlsx output.xlsx
"""

import openpyxl
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
import datetime
import sys

INPUT_FILE = "三氟乙醇精馏1.1-3.30.xlsx"
OUTPUT_FILE = "output.xlsx"

if len(sys.argv) >= 2:
    INPUT_FILE = sys.argv[1]
if len(sys.argv) >= 3:
    OUTPUT_FILE = sys.argv[2]


def time_to_str(val):
    if isinstance(val, datetime.time):
        return val.strftime("%H:%M:%S")
    if isinstance(val, str):
        val = val.strip()
        if "." in val:
            parts = val.split(".")
            hh = parts[0].zfill(2)
            mm = parts[1].zfill(2) if len(parts) > 1 else "00"
            return f"{hh}:{mm}:00"
        return val
    if isinstance(val, (int, float)):
        hh = int(val)
        mm = round((val - hh) * 100)
        return f"{hh:02d}:{mm:02d}:00"
    return val


def parse_headers(sheet):
    row1 = [cell.value for cell in sheet[1]]
    row2 = [cell.value for cell in sheet[2]]

    sample_col_start = None
    sample_col_end = None
    sample_subcols = []

    for i, v in enumerate(row1):
        if v == "取样结果":
            sample_col_start = i

    if sample_col_start is not None:
        for i in range(sample_col_start, len(row2)):
            if row2[i] is not None:
                sample_subcols.append((i, row2[i]))
            elif i > sample_col_start and row1[i] is not None:
                break
        if sample_subcols:
            sample_col_end = sample_subcols[-1][0]

    final_cols = []
    i = 0
    while i < len(row1):
        v = row1[i]

        if v == "取样结果":
            for col_i, sub_name in sample_subcols:
                final_cols.append((col_i, f"取样结果_{sub_name}"))
            i = sample_col_end + 1
            continue

        if v == "备注":
            i += 1
            continue

        if v is not None:
            final_cols.append((i, v))

        i += 1

    return final_cols, 3


def convert_sheet(src_sheet, dst_sheet):
    final_cols, data_start_row = parse_headers(src_sheet)

    headers = [name for _, name in final_cols]
    for col_i, header in enumerate(headers, 1):
        cell = dst_sheet.cell(row=1, column=col_i, value=header)
        cell.font = Font(bold=True, name="Arial")
        cell.alignment = Alignment(horizontal="center")
        cell.fill = PatternFill("solid", start_color="D9E1F2")

    liulubi_src = next((ci for ci, name in final_cols if name == "回流比"), None)
    tfe_src = next((ci for ci, name in final_cols if name == "取样结果_TFE"), None)

    dst_row = 2
    for src_row in src_sheet.iter_rows(min_row=data_start_row, values_only=True):
        row_vals = [src_row[ci] for ci, _ in final_cols]
        if all(v is None for v in row_vals):
            continue

        # 跳过回流比为"关"的行
        if liulubi_src is not None:
            llb = src_row[liulubi_src] if liulubi_src < len(src_row) else None
            if isinstance(llb, str) and llb.strip() == "关":
                continue

        # 跳过取样结果_TFE为空的行
        if tfe_src is not None:
            tfe = src_row[tfe_src] if tfe_src < len(src_row) else None
            if tfe is None:
                continue

        for col_i_out, (col_i_src, col_name) in enumerate(final_cols, 1):
            val = src_row[col_i_src] if col_i_src < len(src_row) else None

            if col_name in ("时间", "回流比"):
                val = time_to_str(val)

            cell = dst_sheet.cell(row=dst_row, column=col_i_out, value=val)
            cell.font = Font(name="Arial")

        dst_row += 1

    for col_cells in dst_sheet.columns:
        max_len = 0
        col_letter = col_cells[0].column_letter
        for cell in col_cells:
            if cell.value:
                length = sum(2 if ord(c) > 127 else 1 for c in str(cell.value))
                max_len = max(max_len, length)
        dst_sheet.column_dimensions[col_letter].width = min(max_len + 2, 30)


def main():
    print(f"读取: {INPUT_FILE}")
    wb_in = openpyxl.load_workbook(INPUT_FILE)
    wb_out = Workbook()
    wb_out.remove(wb_out.active)

    for sheet_name in wb_in.sheetnames:
        print(f"  处理 sheet: {sheet_name}")
        src = wb_in[sheet_name]
        dst = wb_out.create_sheet(title=sheet_name)
        convert_sheet(src, dst)

    wb_out.save(OUTPUT_FILE)
    print(f"完成！输出文件: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()