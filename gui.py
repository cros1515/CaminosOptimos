# gui.py
import tkinter as tk
from tkinter import messagebox
import webbrowser

from pro import run_routing


def parse_coord(text):
    try:
        lat, lon = text.split(",")
        return float(lat.strip()), float(lon.strip())
    except:
        raise ValueError("Formato inválido. Use: lat, lon")


def ejecutar():
    try:
        origin = parse_coord(entry_origen.get())
        dest   = parse_coord(entry_destino.get())

        result = run_routing(origin, dest)

        dist = result["distance_km"]
        t_n  = result["time_normal_min"]
        t_r  = result["time_rain_min"]

        webbrowser.open(result["map_file"])

        messagebox.showinfo(
            "Ruta calculada",
            f"Distancia: {dist:.2f} km\n"
            f"Tiempo normal: {t_n:.1f} min\n"
            f"Tiempo lluvia: {t_r:.1f} min"
        )

    except Exception as e:
        messagebox.showerror("Error", str(e))


root = tk.Tk()
root.title("Rutas Óptimas – Puno")
root.geometry("400x260")
root.resizable(False, False)

tk.Label(root, text="ORIGEN (lat, lon)", font=("Arial", 11, "bold")).pack(pady=5)
entry_origen = tk.Entry(root, width=35)
entry_origen.pack()

tk.Label(root, text="DESTINO (lat, lon)", font=("Arial", 11, "bold")).pack(pady=10)
entry_destino = tk.Entry(root, width=35)
entry_destino.pack()

tk.Button(
    root,
    text="Calcular Ruta",
    command=ejecutar,
    bg="#1e90ff",
    fg="white",
    width=25,
    height=2
).pack(pady=20)

root.mainloop()
