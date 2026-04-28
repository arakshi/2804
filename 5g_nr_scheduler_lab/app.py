"""Streamlit-приложение для демонстрации задачи планировщика 5G NR."""

from pathlib import Path
import io
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt

from core.params import get_params, ModelParams, cqi_mcs_table
from core.radio_model import compute_cell_radius, total_prbs
from core.mcs import prbs_per_mcs, compute_phi_analytical
from core.non_sequential import build_pmf_r2, joint_pmf
from core.monte_carlo import monte_carlo_pmf
from core.pdcch import compute_r1_pdcch
from core.statistics import pmf_stats, plot_fig6_reproduction, plot_pmf_comparison, save_figure
from core.sequential import load_reference_table
from core.export import export_tables_csv_excel, export_html_report, export_text_report

ROOT = Path(__file__).resolve().parent


def apply_css():
    css = (ROOT / "assets" / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def cached_analytical(params_dict: dict):
    params = ModelParams(**params_dict)
    pmf_df, coverage, mcs_tbl = build_pmf_r2(params)
    return pmf_df, coverage, mcs_tbl


@st.cache_data(show_spinner=False)
def cached_mc(params_dict: dict):
    params = ModelParams(**params_dict)
    return monte_carlo_pmf(params)


def ui_params(defaults: ModelParams) -> ModelParams:
    st.sidebar.header("Параметры")
    p = ModelParams(
        fc_ghz=st.sidebar.number_input("fc, ГГц", value=defaults.fc_ghz),
        hA_m=st.sidebar.number_input("hA, м", value=defaults.hA_m),
        hU_m=st.sidebar.number_input("hU, м", value=defaults.hU_m),
        B_mhz=st.sidebar.slider("Полоса B, МГц", 60, 120, int(defaults.B_mhz), 10),
        sigma_db=st.sidebar.number_input("σ, дБ", value=defaults.sigma_db),
        zeta=st.sidebar.number_input("ζ", value=defaults.zeta),
        C_mbps=st.sidebar.number_input("Битрейт C, Мбит/с", value=defaults.C_mbps),
        PT_dBm=st.sidebar.number_input("PT, dBm", value=defaults.PT_dBm),
        N0_dBmHz=st.sidebar.number_input("N0, dBm/Hz", value=defaults.N0_dBmHz),
        sigma_M_db=st.sidebar.number_input("σM, дБ", value=defaults.sigma_M_db),
        GA_dB=st.sidebar.number_input("GA, дБ", value=defaults.GA_dB),
        GU_dB=st.sidebar.number_input("GU, дБ", value=defaults.GU_dB),
        Smin_dB=st.sidebar.number_input("Smin, дБ", value=defaults.Smin_dB),
        wp_mhz=st.sidebar.number_input("Ширина PRB wp, МГц", value=defaults.wp_mhz),
        K=st.sidebar.number_input("K", value=defaults.K, min_value=1),
        mc_iterations=st.sidebar.selectbox("Итерации Monte Carlo", [100_000, 300_000, 500_000], index=0),
        seed=defaults.seed,
    )
    return p


def show_app():
    st.set_page_config(page_title="5G NR Scheduler Lab", layout="wide")
    apply_css()
    st.title("Демонстрационное приложение: Задача планировщика в сетях 5G NR")

    params = ui_params(get_params())
    p_dict = params.__dict__.copy()

    pmf_a, cov_a, mcs_with_phi = cached_analytical(p_dict)
    pb = st.progress(0, text="Выполняется Monte Carlo...")
    pmf_mc, cov_mc = monte_carlo_pmf(params, progress_callback=lambda x: pb.progress(int(x * 100), text="Monte Carlo готов"))
    pb.empty()

    stats_a, stats_mc = pmf_stats(pmf_a), pmf_stats(pmf_mc)
    joint = joint_pmf(params, pmf_a)

    tabs = st.tabs([
        "Главная",
        "Параметры модели",
        "CQI–MCS–SINR",
        "Non-sequential PRB allocation",
        "Monte Carlo vs Analytical",
        "Сравнение полосы B",
        "Графики для ВКР",
        "Экспорт",
    ])

    with tabs[0]:
        st.subheader("О проекте")
        st.markdown("""
        **Логика модели:** UE → планировщик → PDCCH + PDSCH → выделение PRB.  
        **Термины:** PDCCH, PDSCH, PRB, MCS, SINR, r1, r2.
        """)
        c1, c2 = st.columns(2)
        c1.info("Что моделируется: распределение потребности UE в PRB, покрытие и сравнение аналитики/Monte Carlo.")
        c2.success("Что можно вставить в диплом: таблицы, графики PMF, Fig.6, сравнение по полосе B, joint PMF.")

    with tabs[1]:
        st.subheader("Редактируемые и расчётные параметры")
        calc = {
            "Радиус соты rC, м": round(compute_cell_radius(params), 2),
            "Доступные PRB R2": total_prbs(params),
            "Фиксированное r1 (PDCCH)": compute_r1_pdcch(params),
        }
        st.dataframe(pd.DataFrame([p_dict]).rename(columns={"B_mhz": "B, МГц"}), use_container_width=True)
        st.dataframe(pd.DataFrame([calc]), use_container_width=True)
        st.dataframe(prbs_per_mcs(params)[["CQI", "MCS", "nm"]], use_container_width=True)

    with tabs[2]:
        st.subheader("Таблица CQI–MCS–SINR")
        tbl = cqi_mcs_table()
        st.dataframe(tbl, use_container_width=True)
        fig1 = px.line(tbl, x="MCS", y="spectral_eff", markers=True, title="Спектральная эффективность по MCS")
        fig2 = px.line(tbl, x="MCS", y="sinr_thr_db", markers=True, title="Порог SINR по MCS")
        st.plotly_chart(fig1, use_container_width=True)
        st.plotly_chart(fig2, use_container_width=True)

    with tabs[3]:
        st.subheader("Non-sequential PRB allocation")
        st.latex(r"n_m = \left\lceil \frac{C}{e_m\cdot w_p} \right\rceil")
        st.dataframe(mcs_with_phi[["MCS", "spectral_eff", "sinr_thr_db", "nm", "phi"]], use_container_width=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Среднее r2", f"{stats_a['mean']:.3f}")
        c2.metric("STD r2", f"{stats_a['std']:.3f}")
        c3.metric("Coverage probability", f"{cov_a:.3f}")

        fig = px.bar(pmf_a, x="nm", y="pmf", title="PMF распределения r2", labels={"nm": "r2, PRB", "pmf": "Вероятность"})
        fig.add_vline(x=stats_a["mean"], line_color="red", line_dash="dash", annotation_text="Среднее")
        st.plotly_chart(fig, use_container_width=True)
        st.plotly_chart(px.line(mcs_with_phi, x="MCS", y="phi", markers=True, title="Вероятности выбора MCS (phi)"), use_container_width=True)
        st.dataframe(joint, use_container_width=True)

    with tabs[4]:
        st.subheader("Сравнение Monte Carlo и аналитического расчёта")
        st.pyplot(plot_pmf_comparison(pmf_a, pmf_mc))
        comp = pd.DataFrame([
            {"Метод": "Аналитический", "Mean": stats_a["mean"], "STD": stats_a["std"], "Coverage": cov_a},
            {"Метод": "Monte Carlo", "Mean": stats_mc["mean"], "STD": stats_mc["std"], "Coverage": cov_mc},
        ])
        st.dataframe(comp, use_container_width=True)
        st.write(f"Абс. ошибка среднего: **{abs(stats_a['mean'] - stats_mc['mean']):.4f}**")
        st.write(f"Абс. ошибка STD: **{abs(stats_a['std'] - stats_mc['std']):.4f}**")

    with tabs[5]:
        st.subheader("Сравнение по полосе B")
        ref = load_reference_table(ROOT / "data" / "reference_table_iii.csv")
        rows = []
        for b in [60, 70, 80, 90, 100, 110, 120]:
            p2 = ModelParams(**{**p_dict, "B_mhz": b})
            pmf_b, cov_b, _ = cached_analytical(p2.__dict__)
            pmf_mcb, _ = cached_mc(p2.__dict__)
            s_a, s_m = pmf_stats(pmf_b), pmf_stats(pmf_mcb)
            rr = ref[ref["B_MHz"] == b].iloc[0]
            rows.append({
                "B": b,
                "R2": total_prbs(p2),
                "rC": compute_cell_radius(p2),
                "MC Mean": s_m["mean"],
                "Analytical Mean": s_a["mean"],
                "Paper Mean": rr["Mean_nSeq"],
                "MC STD": s_m["std"],
                "Analytical STD": s_a["std"],
                "Paper STD": rr["SD_nSeq"],
                "coverage": cov_b,
                "Paper Mean Seq": rr["Mean_Seq"],
                "Paper STD Seq": rr["SD_Seq"],
            })
        band_df = pd.DataFrame(rows)
        st.dataframe(band_df, use_container_width=True)
        st.plotly_chart(px.line(band_df, x="B", y=["Paper Mean Seq", "Paper Mean"], markers=True,
                                title="Mean(r2) от B: sequential vs non-sequential"), use_container_width=True)
        st.plotly_chart(px.line(band_df, x="B", y=["Paper STD Seq", "Paper STD"], markers=True,
                                title="STD(r2) от B: sequential vs non-sequential"), use_container_width=True)
        st.plotly_chart(px.line(band_df, x="B", y=["MC Mean", "Analytical Mean", "Paper Mean"], markers=True,
                                title="MC vs Analytical vs Paper (non-sequential)"), use_container_width=True)

    with tabs[6]:
        st.subheader("Графики для ВКР")
        p80, _, _ = cached_analytical({**p_dict, "B_mhz": 80})
        p120, _, _ = cached_analytical({**p_dict, "B_mhz": 120})
        st.pyplot(plot_fig6_reproduction(p80, p120))
        st.caption("Рисунок X – Распределение вероятностей потребности пользовательской сессии в ресурсных блоках PDSCH при non-sequential PRB allocation")
        p100 = ModelParams(**{**p_dict, "B_mhz": 100})
        pmf_100, _, _ = cached_analytical(p100.__dict__)
        pmf_100_mc, _ = cached_mc(p100.__dict__)
        st.pyplot(plot_pmf_comparison(pmf_100, pmf_100_mc))
        st.caption("Рисунок X – Сравнение аналитического расчёта и метода Монте-Карло для распределения r2")

    with tabs[7]:
        st.subheader("Экспорт результатов")
        if st.button("Сохранить все графики PNG (300 DPI)"):
            p80, _, _ = cached_analytical({**p_dict, "B_mhz": 80})
            p120, _, _ = cached_analytical({**p_dict, "B_mhz": 120})
            save_figure(plot_fig6_reproduction(p80, p120), ROOT / "results/plots/pmf_nonseq_80_120mhz.png")
            save_figure(plot_pmf_comparison(pmf_a, pmf_mc), ROOT / f"results/plots/mc_vs_analytical_{int(params.B_mhz)}mhz.png")
            st.success("PNG сохранены в results/plots")

        tables = {
            "pmf_analytical": pmf_a,
            "pmf_monte_carlo": pmf_mc,
            "mcs_phi": mcs_with_phi,
            "joint_pmf": joint,
        }
        if st.button("Сохранить таблицы CSV и Excel"):
            xlsx = export_tables_csv_excel(tables, ROOT / "results/tables")
            st.success(f"Таблицы сохранены. Excel: {xlsx.name}")

        html = "<h1>Отчёт 5G NR Scheduler</h1><p>Сформировано автоматически.</p>"
        text = f"Mean аналитика={stats_a['mean']:.4f}, Mean MC={stats_mc['mean']:.4f}"
        if st.button("Сформировать HTML и TXT/MD отчёт"):
            export_html_report(html, ROOT / "results/reports/report.html")
            export_text_report(text, ROOT / "results/reports/report.md")
            st.success("Отчёты сохранены в results/reports")

        csv_bytes = pmf_a.to_csv(index=False).encode("utf-8")
        st.download_button("Скачать PMF non-seq (CSV)", data=csv_bytes, file_name="pmf_nonseq.csv", mime="text/csv")


if __name__ == "__main__":
    show_app()
