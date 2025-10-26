"""
beamforming_desktop_tk.py

Tkinter fallback GUI for the beamforming demos.
Left: demo selector + parameters. Right: matplotlib figure canvas.

This avoids PySimpleGUI and runs with standard tkinter (bundled with CPython on Windows).

Run:
    python beamforming_desktop_tk.py

"""
from __future__ import annotations
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import math
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Import computations from demo modules
from LCMVBeamforming import lcmv_beamforming
from GSCBeamforming import GSCBeamforming
from GSCBeamforming2D import GSCBeamforming2D, UniformArray2D

# Helper: parse comma separated floats
def parse_floats(text, dtype=float):
    try:
        return np.array([dtype(x.strip()) for x in str(text).split(',') if x.strip()])
    except Exception:
        return np.array([])

class BeamformingApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Beamforming Demos — Desktop (Tkinter)')
        self.geometry('1100x700')

        self.demo_var = tk.StringVar(value='LCMV (ULA)')

        # Left frame for controls
        ctrl_frame = ttk.Frame(self, width=360)
        ctrl_frame.pack(side='left', fill='y', padx=8, pady=8)

        ttk.Label(ctrl_frame, text='Select demo').pack(anchor='w')
        demo_cb = ttk.Combobox(ctrl_frame, textvariable=self.demo_var, values=['LCMV (ULA)', 'GSC (ULA)', 'GSC 2D (UPA)'], state='readonly')
        demo_cb.pack(fill='x')
        demo_cb.bind('<<ComboboxSelected>>', lambda e: self.build_params())

        self.params_container = ttk.Frame(ctrl_frame)
        self.params_container.pack(fill='both', expand=True, pady=(8,0))

        btn_frame = ttk.Frame(ctrl_frame)
        btn_frame.pack(fill='x', pady=6)
        run_btn = ttk.Button(btn_frame, text='Run', command=self.on_run)
        run_btn.pack(side='left', padx=4)
        exit_btn = ttk.Button(btn_frame, text='Exit', command=self.quit)
        exit_btn.pack(side='left', padx=4)

        # Output parameters area (read-only)
        out_label = ttk.Label(ctrl_frame, text='Outputs')
        out_label.pack(anchor='w', pady=(8,0))
        self.output_text = tk.Text(ctrl_frame, height=10, wrap='word')
        self.output_text.pack(fill='both', expand=False)
        self.output_text.configure(state='disabled')

    # Right frame for figure
        fig_frame = ttk.Frame(self)
        fig_frame.pack(side='right', fill='both', expand=True, padx=8, pady=8)
        self.fig = plt.Figure(figsize=(7,6))
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=fig_frame)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)

        # dictionary of input widgets (entries)
        self.entries = {}
        self.view_cb = None

        self.build_params()

    def clear_params(self):
        for w in self.params_container.winfo_children():
            w.destroy()
        self.entries.clear()

    def add_entry(self, label, key, default=''):
        row = ttk.Frame(self.params_container)
        row.pack(fill='x', pady=2)
        ttk.Label(row, text=label).pack(side='left')
        ent = ttk.Entry(row)
        ent.pack(side='right', fill='x', expand=True)
        ent.insert(0, str(default))
        self.entries[key] = ent

    def build_params(self):
        self.clear_params()
        demo = self.demo_var.get()
        if demo == 'LCMV (ULA)':
            self.add_entry('M (antennas)', 'M', '8')
            self.add_entry('N (snapshots)', 'N', '200')
            self.add_entry('theta (deg, comma)', 'theta', '30,0,-30')
            self.add_entry('theta0 (deg)', 'theta0', '30')
            self.add_entry('g (gain)', 'g', '1')
            self.add_entry('sv (comma)', 'sv', '1,1,1')
            self.add_entry('nv (noise var)', 'nv', '0.1')
            self.add_entry('seed', 'seed', '42')
        elif demo == 'GSC (ULA)':
            self.add_entry('M (antennas)', 'M', '16')
            self.add_entry('N (snapshots)', 'N', '200')
            self.add_entry('theta (deg, comma)', 'theta', '30,0,-10')
            self.add_entry('theta0 (deg, comma)', 'theta0', '30,-10')
            self.add_entry('g (comma)', 'g', '1,0,1')
            self.add_entry('sv (comma)', 'sv', '1,1,1')
            self.add_entry('nv (noise var)', 'nv', '0.1')
            self.add_entry('seed', 'seed', '42')
        else:  # GSC 2D
            self.add_entry('M (E^2)', 'M', '25')
            self.add_entry('N (snapshots)', 'N', '200')
            self.add_entry('phi (deg, comma)', 'phi', '0,90,-30')
            self.add_entry('phi0 (deg)', 'phi0', '0,90')
            self.add_entry('theta (deg, comma)', 'theta', '45,45,10')
            self.add_entry('theta0 (deg, comma)', 'theta0', '45,45')
            self.add_entry('g (comma)', 'g', '1,1,0')
            self.add_entry('sv (comma)', 'sv', '1,1,1')
            self.add_entry('nv (noise var)', 'nv', '0.5')
            self.add_entry('seed', 'seed', '42')
            # view selection
            row = ttk.Frame(self.params_container)
            row.pack(fill='x', pady=4)
            ttk.Label(row, text='View').pack(side='left')
            self.view_cb = ttk.Combobox(row, values=['Heatmap','3D Surface','Azimuth cut','Elevation cut','Max-hold'], state='readonly')
            self.view_cb.set('Heatmap')
            self.view_cb.pack(side='right', fill='x', expand=True)

    def on_run(self):
        demo = self.demo_var.get()
        try:
            # clear previous figure and outputs
            for k, ent in self.entries.items():
                pass
            # reset outputs
            self.output_text.configure(state='normal')
            self.output_text.delete('1.0', tk.END)
            self.output_text.configure(state='disabled')
            # clear figure
            self.fig.clf()

            if demo == 'LCMV (ULA)':
                M = int(self.entries['M'].get())
                N = int(self.entries['N'].get())
                theta = parse_floats(self.entries['theta'].get())
                theta0 = float(self.entries['theta0'].get())
                g = float(self.entries['g'].get())
                sv = parse_floats(self.entries['sv'].get())
                nv = float(self.entries['nv'].get())
                seed = int(self.entries['seed'].get())
                np.random.seed(seed)
                wopt, ag, th, yy, Umat, Mx, e1, e2 = lcmv_beamforming(M, N, theta, theta0, g, sv, nv, save_figs=False, show_figs=False)

                # 2x1 grid (stacked): beam pattern (top) | outputs (time series) (bottom)
                ax1 = self.fig.add_subplot(2,1,1)
                ax2 = self.fig.add_subplot(2,1,2)
                ax1.plot(th, np.abs(ag)**2)
                ax1.set_xlabel('Angle [deg]'); ax1.set_ylabel('Beam pattern'); ax1.grid(True)
                ax1.set_title(f'LCMV Beam Pattern (M={M})')

                ax2.plot(np.abs(yy), label='Beamformer output')
                try:
                    idx = int(np.argmin(np.abs(np.asarray(theta) - float(theta0))))
                except Exception:
                    idx = 0
                if Umat.shape[1] > idx:
                    ax2.plot(np.abs(Umat[:, idx]), '--', label='Desired signal')
                ax2.plot(np.abs(Mx), ':', label='Beamformer input')
                ax2.set_xlabel('Time samples'); ax2.set_ylabel('Amplitude'); ax2.grid(True)
                ax2.legend(); ax2.set_title('LCMV Outputs')

                out = f"e1 = {e1:.6f}\ne2 = {e2:.6f}\n\nwopt (first 10) = {np.array2string(np.asarray(wopt).flatten()[:10], precision=4)}\n"
                self.output_text.configure(state='normal')
                self.output_text.insert('1.0', out)
                self.output_text.configure(state='disabled')
                self.canvas.draw()
                messagebox.showinfo('Done', f'e1={e1:.4f}, e2={e2:.4f}')

            elif demo == 'GSC (ULA)':
                M = int(self.entries['M'].get())
                N = int(self.entries['N'].get())
                theta = parse_floats(self.entries['theta'].get())
                theta0 = parse_floats(self.entries['theta0'].get())
                g = parse_floats(self.entries['g'].get())
                sv = parse_floats(self.entries['sv'].get())
                nv = float(self.entries['nv'].get())
                seed = int(self.entries['seed'].get())
                np.random.seed(seed)
                e1, e2, wopt = GSCBeamforming(M, N, theta, theta0, g, sv, nv, view=0)

                # 2x2 grid: cartesian beam, polar beam, time-placeholder, weights mag
                delta = 0.5
                r = 0.1
                th = np.arange(-90 + r, 90 + r, r)
                ag = np.empty_like(th, dtype=complex)
                i_arr = np.arange(M)
                for k_idx, thk in enumerate(th):
                    aa = np.exp(-1j * i_arr * 2 * math.pi * delta * math.sin(math.radians(thk)))
                    ag[k_idx] = np.conj(wopt).T @ aa

                ax1 = self.fig.add_subplot(2,2,1)
                ax2 = self.fig.add_subplot(2,2,2, projection='polar')
                ax3 = self.fig.add_subplot(2,2,3)
                ax4 = self.fig.add_subplot(2,2,4)

                ax1.plot(th, np.abs(ag)**2)
                ax1.set_xlabel('Angle [deg]'); ax1.set_ylabel('Beam pattern'); ax1.grid(True)
                ax1.set_title(f'GSC Beam Pattern (M={M})')

                ax2.plot(np.deg2rad(th), np.abs(ag)**2)
                ax2.set_title('Polar Beam Pattern')

                ax3.plot(np.arange(100), np.zeros(100))
                ax3.set_title('Signals (not simulated)')

                ax4.bar(np.arange(wopt.size), np.abs(wopt))
                ax4.set_title('Weights magnitude')

                out = f"e1 = {e1:.6f}\ne2 = {e2:.6f}\n\nwopt (first 10) = {np.array2string(np.asarray(wopt).flatten()[:10], precision=4)}\n"
                self.output_text.configure(state='normal')
                self.output_text.insert('1.0', out)
                self.output_text.configure(state='disabled')
                self.canvas.draw()
                messagebox.showinfo('Done', f'e1={e1:.4f}, e2={e2:.4f}')

            else:  # GSC 2D
                M = int(self.entries['M'].get())
                N = int(self.entries['N'].get())
                phi = parse_floats(self.entries['phi'].get())
                phi0 = parse_floats(self.entries['phi0'].get())
                theta = parse_floats(self.entries['theta'].get())
                theta0 = parse_floats(self.entries['theta0'].get())
                g = parse_floats(self.entries['g'].get())
                sv = parse_floats(self.entries['sv'].get())
                nv = float(self.entries['nv'].get())
                seed = int(self.entries['seed'].get())
                view = (self.view_cb.get() if self.view_cb is not None else 'Heatmap')
                np.random.seed(seed)
                maxbeam, mhbw, Mhbw, e1, e2, wopt = GSCBeamforming2D(M, N, phi, phi0, theta, theta0, g, sv, nv, view=0)

                # Build a 2x2 grid: antenna structure, 3D surface, heatmap, signals placeholder
                delta = 0.5
                aar = UniformArray2D(M, delta)

                # moderate resolution to keep responsiveness
                r = 2.0
                s = 2.0
                ph_grid = np.arange(-180 + r, 180 + r, r)
                th_grid = np.arange(0 + s, 90 + s, s)
                BT = np.zeros((th_grid.size, ph_grid.size), dtype=float)
                for k_idx, phdeg in enumerate(ph_grid):
                    phrad = math.radians(phdeg)
                    cos_ph, sin_ph = math.cos(phrad), math.sin(phrad)
                    for h_idx, thdeg in enumerate(th_grid):
                        thrad = math.radians(thdeg)
                        omega = np.array([
                            -2 * math.pi * cos_ph * math.sin(thrad),
                            -2 * math.pi * sin_ph * math.sin(thrad),
                            -2 * math.pi * math.cos(thrad)
                        ], dtype=float)
                        aa = np.exp(1j * (aar.T @ omega))
                        val = np.conj(wopt).T @ aa
                        BT[h_idx, k_idx] = np.abs(val)**2

                ax1 = self.fig.add_subplot(2,2,1)
                ax2 = self.fig.add_subplot(2,2,2, projection='3d')
                ax3 = self.fig.add_subplot(2,2,3)
                ax4 = self.fig.add_subplot(2,2,4)

                # Antenna positions
                ax1.scatter(aar[0,:], aar[1,:])
                ax1.set_aspect('equal'); ax1.grid(True)
                ax1.set_title(f'Structure of {M}-element antenna array')

                # 3D surface
                PH, TH = np.meshgrid(ph_grid, th_grid, indexing='xy')
                ax2.plot_surface(PH, TH, BT, linewidth=0, antialiased=True)
                ax2.set_xlabel('Azimuth φ [deg]'); ax2.set_ylabel('Elevation θ [deg]'); ax2.set_zlabel('Beam pattern')
                ax2.set_title('GSC 2D — 3D Surface')

                # heatmap/contour
                im = ax3.imshow(BT, origin='lower', aspect='auto', extent=[ph_grid.min(), ph_grid.max(), th_grid.min(), th_grid.max()])
                ax3.set_xlabel('Azimuth φ [deg]'); ax3.set_ylabel('Elevation θ [deg]')
                ax3.set_title('GSC 2D — Heatmap')

                # signals placeholder
                ax4.plot(np.arange(100), np.zeros(100))
                ax4.set_title('Signals (not simulated)')

                out = f"maxbeam={maxbeam}\nmhbw={mhbw}\nMhbw={Mhbw}\ne1={e1:.6f}\ne2={e2:.6f}\n\nwopt (first 10) = {np.array2string(np.asarray(wopt).flatten()[:10], precision=4)}\n"
                self.output_text.configure(state='normal')
                self.output_text.insert('1.0', out)
                self.output_text.configure(state='disabled')
                self.canvas.draw()
                messagebox.showinfo('Done', f'maxbeam={maxbeam}, e1={e1:.4f}, e2={e2:.4f}')

        except Exception as ex:
            messagebox.showerror('Error', str(ex))

if __name__ == '__main__':
    app = BeamformingApp()
    app.mainloop()
