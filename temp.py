"""Объединение CSV: заголовок есть в каждом файле, сохраняется только первый."""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog


def merge_csv_files(file_paths, output_path):
    """Заголовки последующих файлов пропускаются, данные добавляются по порядку."""
    paths = [Path(path) for path in file_paths]
    if not paths:
        raise ValueError("Не выбраны CSV-файлы.")

    first = paths[0]
    with first.open("rb") as source:
        header = source.readline()
    if not header:
        raise ValueError(f"Первый файл пуст: {first}")
    newline = b"\r\n" if header.endswith(b"\r\n") else b"\n"
    output_path = Path(output_path)
    output = output_path.open("xb")

    try:
        with output:
            last_byte = b"\n"
            for index, path in enumerate(paths):
                with path.open("rb") as source:
                    if index > 0:
                        source.readline()  # Заголовок уже сохранён из первого файла.
                    chunk = source.read(1024 * 1024)
                    if chunk and last_byte not in (b"\n", b"\r"):
                        output.write(newline)
                    while chunk:
                        output.write(chunk)
                        last_byte = chunk[-1:]
                        chunk = source.read(1024 * 1024)
    except BaseException:
        output_path.unlink(missing_ok=True)
        raise
    return output_path


def main():
    root = tk.Tk()
    root.withdraw()
    try:
        file_count = simpledialog.askinteger(
            "Количество файлов", "Сколько CSV-файлов объединить?",
            parent=root, minvalue=1,
        )
        if file_count is None:
            return
        file_paths = []
        for index in range(file_count):
            path = filedialog.askopenfilename(
                parent=root,
                title=f"Выберите CSV-файл {index + 1} из {file_count}",
                filetypes=[("CSV", "*.csv"), ("Все файлы", "*.*")],
            )
            if not path:
                return
            file_paths.append(path)
        save_path = filedialog.asksaveasfilename(
            parent=root,
            title="Сохранить объединённый CSV",
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv"), ("Все файлы", "*.*")],
            confirmoverwrite=False,
        )
        if not save_path:
            return
        try:
            output_path = merge_csv_files(file_paths, save_path)
        except (OSError, ValueError) as error:
            messagebox.showerror("Ошибка объединения CSV", str(error), parent=root)
            return
        messagebox.showinfo(
            "CSV объединены",
            f"Объединено файлов: {len(file_paths)}\n"
            f"Первый файл: {Path(file_paths[0]).name}\n"
            f"Результат: {output_path}",
            parent=root,
        )
        print(output_path)
    finally:
        root.destroy()


if __name__ == "__main__":
    main()
