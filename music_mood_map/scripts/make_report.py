"""Builds report.pdf and model_card.pdf from results/results.json and the figures.

Run after the notebook:  python scripts/make_report.py
Every number in the text comes from results.json, nothing is typed by hand.
"""
import json
import os
import re
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

with open("results/results.json") as f:
    R = json.load(f)
FIG = "results"
AUTHOR = "Ussenkhan Yersultan Altayuly"

ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["Normal"], fontSize=9.2, leading=12.2, spaceAfter=4)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=13, spaceBefore=8, spaceAfter=4)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=10.5, spaceBefore=5, spaceAfter=3)
small = ParagraphStyle("s", parent=body, fontSize=7.8, leading=9.5, textColor=colors.HexColor("#444444"))


def P(t, st=body):
    return Paragraph(t, st)


def fig(name, width_cm=15.5):
    path = f"{FIG}/{name}.png"
    if not os.path.exists(path):
        return P(f"[missing figure {name}]", small)
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    return Image(path, width=width_cm * cm, height=width_cm * cm * h / w)


def table(rows, widths=None, font=7.8):
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), font), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef6")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    return t


def ms(d, key, nd=3):
    return f"{d[key]['mean']:.{nd}f} ± {d[key]['std']:.{nd}f}"


m, s1, k1 = R["meta"], R["stage1_stability"], R["stage1_k"]
nul, g1, dimred = R["stage1_null"], R["stage1_genre"], R["stage1_dimred"]
g2, pv, bsw = R["stage2_gen"], R["stage2_privacy"], R["stage2_beta"]
a3, b3, c3 = R["stage3a"], R["stage3b"], R["stage3c"]
s4, reid = R["stage4"], R["stage5_reid"]
K = k1["chosen_k"]

# ------------------------------------------------------------------ verdict on the thesis
pop_small = a3["eps2_cluster"] < 0.02
genre_stronger = a3["v_genre"] > a3["v_pop"]
lift_lo, lift_hi = b3["model"]["lift_ci"]
lean = lift_lo > 0
if pop_small and genre_stronger:
    verdict = ("<b>Verdict: mostly not supported.</b> In this data the clusters follow sound (and genre) much more "
               "than popularity. Popularity does show a small, measurable link, so the thesis is true only in a weak sense.")
elif not pop_small and not genre_stronger:
    verdict = "<b>Verdict: supported.</b> Popularity is at least as strongly tied to the clusters as genre is."
else:
    verdict = ("<b>Verdict: partly supported.</b> The popularity link is visible, but it is not clearly stronger "
               "than the link with genre or sound.")

if a3["p_cluster"] < 0.01:
    pop_for = f"popularity differs between clusters (p = {a3['p_cluster']:.2g})"
else:
    pop_for = f"no clear popularity difference between clusters (p = {a3['p_cluster']:.2g}), so little support here"

story = []
story += [P("<b>The Music Mood Map: taste and bias</b>", ParagraphStyle("t", parent=ss["Title"], fontSize=17, spaceAfter=2)),
          P(f"{AUTHOR} · Machine Learning II, RK2 · Variant 9 · FMA data, {m['n_tracks']:,} tracks · seed {m['seed']}", small),
          Spacer(1, 4)]

# ------------------------------------------------------------------ 1 problem
story += [P("1. Problem, thesis and data", h1),
          P("A streaming service wants mood-based playlists and suspects that its recommendations favour popular artists. "
            "I test the thesis <b>\"clusters follow popularity, not sound\"</b>. The plan is simple: cluster tracks using sound only, "
            "then check whether the clusters, and a similar-track recommender, still line up with popularity, region or language."),
          P(f"<b>Data.</b> Free Music Archive (FMA) metadata: Echo Nest audio features (acousticness, danceability, energy, "
            f"instrumentalness, liveness, speechiness, tempo, valence), listens, top genre, artist coordinates. After dropping rows "
            f"without features or listens there are {m['n_tracks']:,} tracks. Popularity = listens (log scale). Region is a rough box "
            f"around the artist coordinates and exists for only {a3['n_region']:,} tracks; a language code exists for {a3['n_language']:,}. "
            f"The data is public and anonymized. Listens measure one website, not taste in general."),
          fig("eda_overview", 15.5)]

# ------------------------------------------------------------------ 2 stage 1
bk = {int(r["k"]): r for r in k1["table"]}
story += [P("2. Stage 1: clustering and dimensionality reduction", h1),
          P(f"<b>Methods.</b> Features are log-transformed where skewed and standardised. Dimensionality reduction: PCA (first two components keep "
            f"{100 * dimred['pca_var_pc1_pc2']:.0f}% of variance) and t-SNE (perplexity 30, 4000-track sample). Clustering: KMeans and Gaussian Mixture. "
            f"To see whether the 2D pictures can be trusted I measured trustworthiness (10 neighbours): PCA {dimred['trust_pca']:.2f}, "
            f"t-SNE {dimred['trust_tsne']:.2f}. Distances between far-away groups in t-SNE should not be read as real distances."),
          P(f"<b>Number of clusters.</b> Four criteria (silhouette, Davies-Bouldin, Calinski-Harabasz, GMM BIC) voted "
            f"{k1['votes']}, so k = {K}. Silhouette at k = {K} is {bk[K]['silhouette']:.3f}. "
            f"<b>Stability</b>: 20 bootstrap fits compared with the full-data labels give ARI {s1['ari_mean']:.3f} ± {s1['ari_std']:.3f} "
            f"(worst {s1['ari_min']:.3f}). KMeans and GMM agree with ARI {s1['kmeans_vs_gmm_ari']:.3f}."),
          fig("choose_k", 16.5)]

rows = [["cluster", "mood (plain words)", "tracks", "top genre", "genre share", "median listens"]]
for p in R["stage1_profiles"]:
    rows.append([p["cluster"], p["mood"], f"{p['tracks']:,}", p["top_genre"], f"{p['top_genre_share']:.2f}", f"{p['median_listens']:.0f}"])
story += [P("<b>Cluster profiles.</b> Names are generated from the two features that stand out most in each cluster."),
          table(rows, [1.2 * cm, 5.5 * cm, 1.7 * cm, 3 * cm, 2 * cm, 2.6 * cm]), Spacer(1, 4),
          P(f"<b>Compared with official genres.</b> ARI {g1['ari']:.3f}, NMI {g1['nmi']:.3f}, homogeneity {g1['homogeneity']:.3f}. "
            f"The clusters are about mood, which cuts across genres, so a low match with genre is expected and is not a failure."),
          fig("stage1_maps", 16.5),
          P(f"<b>The trap: a null model.</b> KMeans returns k groups for any data. I ran the same silhouette on data with no cluster structure: "
            f"shuffled columns and one Gaussian blob with the same covariance. At k = {K} the silhouette is {nul['sil_real']:.3f} for real data, "
            f"{nul['sil_shuffle']:.3f} for shuffled columns and {nul['sil_gauss']:.3f} for the Gaussian blob. Bootstrap ARI on the shuffled data is "
            f"{nul['ari_null_mean']:.3f} versus {s1['ari_mean']:.3f} on real data. "
            f"Lesson: a silhouette that looks fine does not prove clusters exist; what matters is the gap to the null curve and how the "
            f"clusters behave on resampling. Audio features form a continuous cloud, so the clusters are useful <i>slices</i> of it, not natural islands."),
          fig("stage1_null_model", 8.5)]

# ------------------------------------------------------------------ 3 stage 2
story += [P("3. Stage 2: generative models", h1),
          P(f"<b>Setup.</b> Top 8 genres, 80/20 train/test split, scaler fitted on train. VAE: 2-d latent for pictures and a 4-d latent for the comparison. "
            f"GAN: conditional WGAN-GP (genre as condition, gradient penalty 10, 5 critic steps per generator step). Everything is repeated for "
            f"{g2['n_seeds']} seeds; values are mean ± std."),
          P("<b>Beta sweep (2-d latent).</b> "
            + "; ".join(f"β={r['beta']}: recon {r['recon_mean']:.2f}, KL {r['kl_mean']:.2f}" for r in bsw)
            + ". When β grows the KL term drops and the reconstruction error grows: the encoder is pushed to ignore the input. "
              "At the largest β the KL is close to zero, which is posterior collapse: the latent space carries no information."),
          fig("stage2_latent", 14.5), fig("stage2_beta_sweep", 11.5)]

rows = [["metric", "cWGAN-GP", "VAE (β=1, 4-d)", "real floor / reference"],
        ["Fréchet distance to test (lower better)", ms(g2, "fd_gan", 2), ms(g2, "fd_vae", 2), ms(g2, "fd_real_floor", 2) + " (train vs test)"],
        ["mode collapse: regions covered of 8", ms(g2, "covered_gan", 1), ms(g2, "covered_vae", 1), "8"],
        ["total variation of region shares", ms(g2, "tv_gan"), ms(g2, "tv_vae"), "0"],
        ["spread ratio (1 = same as real)", ms(g2, "spread_gan"), ms(g2, "spread_vae"), "1"],
        ["TSTR: valence R² on real test", ms(g2, "val_r2_TSTR_gan"), ms(g2, "val_r2_TSTR_vae"), ms(g2, "val_r2_TRTR") + " (real train)"],
        ["TSTR: genre accuracy", ms(g2, "genre_acc_TSTR_gan"), "no labels", ms(g2, "genre_acc_TRTR") + f" (majority {g2['majority_baseline_acc']:.2f})"],
        ["TSTR: genre macro-F1", ms(g2, "genre_f1_TSTR_gan"), "no labels", ms(g2, "genre_f1_TRTR")]]
story += [P("<b>GAN vs VAE.</b>"), table(rows, [5.6 * cm, 3.3 * cm, 3.3 * cm, 4.9 * cm]), Spacer(1, 4),
          P(f"<b>Mode collapse test.</b> I cut the real data into 8 regions with KMeans and counted how many regions the generated data reaches "
            f"(a region counts if it gets at least 20% of its real share). A collapsed generator would cover few regions and have a small spread ratio. "
            f"Here the GAN covers {g2['covered_gan']['mean']:.1f} of 8 regions with spread ratio {g2['spread_gan']['mean']:.2f}."),
          P(f"<b>Did synthetic data help?</b> Training on GAN data gives valence R² {g2['val_r2_TSTR_gan']['mean']:.3f} versus "
            f"{g2['val_r2_TRTR']['mean']:.3f} for real training data; the difference is "
            f"{g2['val_r2_TRTR']['mean'] - g2['val_r2_TSTR_gan']['mean']:.3f} while the seed-to-seed std is about {g2['val_r2_TSTR_gan']['std']:.3f}. "
            f"For genre, synthetic data reaches {g2['genre_acc_TSTR_gan']['mean']:.3f} accuracy versus {g2['genre_acc_TRTR']['mean']:.3f} on real data. "
            f"Synthetic data is a usable substitute only to the degree that the gap stays small compared with the noise."),
          P(f"<b>Privacy check.</b> Median distance of a generated track to the nearest real <i>train</i> track vs nearest <i>test</i> track: "
            f"GAN {pv['gan']['median_d_train']:.3f} vs {pv['gan']['median_d_test']:.3f} (ratio {pv['gan']['ratio_train_over_test']:.2f}); "
            f"VAE {pv['vae']['median_d_train']:.3f} vs {pv['vae']['median_d_test']:.3f} (ratio {pv['vae']['ratio_train_over_test']:.2f}). "
            f"A ratio well below 1 would mean memorisation. Share of near-copies of train tracks: GAN {pv['gan']['share_near_copies']:.3f}, "
            f"VAE {pv['vae']['share_near_copies']:.3f} (baseline {pv['gan']['baseline_share']:.2f}, the level real tracks have among themselves)."),
          fig("stage2_real_vs_fake", 15.5)]

# ------------------------------------------------------------------ 4 stage 3
pr = b3["model"]
rows = [["gap metric", "value", "95% bootstrap CI"],
        ["demographic parity gap (hit flags)", f"{c3['dp']:.3f}", f"[{c3['dp_ci'][0]:.3f}, {c3['dp_ci'][1]:.3f}]"],
        ["equalized odds gap", f"{c3['eo']:.3f}", f"[{c3['eo_ci'][0]:.3f}, {c3['eo_ci'][1]:.3f}]"]]
inter = c3["intersectional"]
irow = [["subgroup (region × genre)", "test n", "flagged rate", "95% CI"]]
if inter:
    for r in [inter[0], inter[-1]]:
        irow.append([r["cell"], r["n"], f"{r['flagged_rate']:.3f}", f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]"])
pts = c3["points"]
story += [P("4. Stage 3: ethics and bias", h1),
          P(f"<b>Do clusters follow popularity, region or language?</b> Popularity differs between clusters (Kruskal-Wallis p = {a3['p_cluster']:.2g}), "
            f"but the effect size is small: ε² = {a3['eps2_cluster']:.4f} for clusters versus {a3['eps2_genre']:.4f} for genre. "
            f"Association strength (Cramér's V) of the cluster with: popularity tier {a3['v_pop']:.3f}, region {a3['v_region']:.3f}, "
            f"language {a3['v_language']:.3f}, genre {a3['v_genre']:.3f}. A gradient-boosting model that sees only sound predicts log-listens "
            f"with CV R² = {a3['r2_sound_pop_mean']:.3f} ± {a3['r2_sound_pop_std']:.3f} (shuffled target: {a3['r2_shuffled_mean']:.3f})."),
          P(f"<b>Does the recommender lean to popular tracks?</b> Recommended tracks are on average {pr['lift_mean']:.3f} log-listens more popular than the query "
            f"track (95% CI [{lift_lo:.3f}, {lift_hi:.3f}]; random lists: {b3['random']['lift_mean']:.3f}). Rank correlation between how often a track is recommended "
            f"and its popularity: {pr['spearman_exposure_pop']:.3f}. Gini of exposure: {pr['gini_exposure']:.3f} (random: {b3['random']['gini_exposure']:.3f}). "
            f"A pure sound-based recommender {'does' if lean else 'does not clearly'} lean to popular tracks here."),
          fig("stage3_exposure", 14.5),
          P(f"<b>Fairness of a \"hit\" model across regions.</b> Gradient boosting on sound only, AUC {c3['auc']:.3f}, balanced accuracy {c3['bal_acc']:.3f}. "
            f"Region is not an input."),
          table(rows, [6 * cm, 3 * cm, 4 * cm]), Spacer(1, 3)]
if inter:
    story += [P(f"<b>Intersectional subgroup</b> (overall flagged rate {c3['overall_flag_rate']:.3f}; lowest and highest cell shown):"),
              table(irow, [6 * cm, 2 * cm, 3 * cm, 4 * cm])]
px = c3["proxy"]
story += [Spacer(1, 3),
          P(f"<b>Proxy feature.</b> The audio feature that best separates North American artists from the rest is <b>{px['feature']}</b> "
            f"(single-feature AUC {px['single_auc'][px['feature']]:.3f}). All features together predict region with AUC "
            f"{px['region_auc_all'][0]:.3f} ± {px['region_auc_all'][1]:.3f}; without that feature {px['region_auc_without'][0]:.3f} ± {px['region_auc_without'][1]:.3f}. "
            f"Retraining the hit model without it gives a parity gap of {px['dp_without_proxy'][0]:.3f} "
            f"[{px['dp_without_proxy'][1]:.3f}, {px['dp_without_proxy'][2]:.3f}] versus {c3['dp']:.3f} before: dropping one feature does not remove the group signal, "
            f"because sound as a whole still carries it."),
          P(f"<b>Mitigation and trade-off.</b> Per-group thresholds (learned on out-of-fold train scores). Strength 0 → 1: parity gap "
            f"{pts['0.0']['dp'][0]:.3f} → {pts['1.0']['dp'][0]:.3f} (CI at 1.0: [{pts['1.0']['dp'][1]:.3f}, {pts['1.0']['dp'][2]:.3f}]); "
            f"equalized-odds gap {pts['0.0']['eo'][0]:.3f} → {pts['1.0']['eo'][0]:.3f}; balanced accuracy {pts['0.0']['bacc']:.3f} → {pts['1.0']['bacc']:.3f}. "
            f"Equalising selection rates can move the equalized-odds gap in a different direction, because the groups also differ in their real hit rates; "
            f"you cannot satisfy every fairness definition at once."),
          fig("stage3_tradeoff", 14),
          P(f"<b>Thesis check.</b> {verdict} Evidence <i>for</i>: "
            f"{pop_for}; "
            f"recommendations {'lean' if lean else 'do not clearly lean'} to popular tracks (lift {pr['lift_mean']:.3f}). "
            f"Evidence <i>against</i>: the effect size is small (ε² = {a3['eps2_cluster']:.4f}), genre explains popularity differences "
            f"{'more' if a3['eps2_genre'] > a3['eps2_cluster'] else 'less'} than clusters do, sound alone predicts popularity weakly (R² {a3['r2_sound_pop_mean']:.2f}), "
            f"and the clusters are built from sound by construction. Region and language are missing for most tracks, so conclusions about them are weaker. "
            f"The Model Card (separate page) summarises who could be harmed.")]

# ------------------------------------------------------------------ 5 stage 4
nd = s4["n_drift_new"]
story += [P("5. Stage 4: deployment and monitoring", h1),
          P("<b>Service.</b> FastAPI with <i>/health</i> and <i>/predict</i>; Pydantic checks ranges (0-1 for most features, tempo 0-300) and returns "
            "HTTP 422 on bad input. <i>/predict</i> returns the mood cluster and the k most similar tracks. The model file is loaded from "
            "<i>MODEL_PATH</i>; without it the API answers 503 instead of guessing. Docker image, 10+ pytest tests, GitHub Actions (ruff lint, pytest, docker build), "
            "MLflow run logged from the notebook. Rollback steps are in the README."),
          P(f"<b>Drift simulation.</b> A batch of \"new releases\" where 30% of tracks are more energetic, less acoustic, 12% faster and more danceable. "
            f"PSI and the KS test flag {nd} of 8 features as drifted (PSI limit 0.25 or KS p &lt; 0.01); on a control batch drawn from the same data "
            f"{s4['n_drift_control']} of 8 are flagged. Note that with {m['n_tracks']:,} tracks the KS test is very sensitive, so PSI is the more useful alarm and "
            f"the KS test is a second opinion. Effects on the product: share of tracks in each mood cluster moves from "
            f"{[round(x, 2) for x in s4['cluster_share_old']]} to {[round(x, 2) for x in s4['cluster_share_new']]}; mean distance to the nearest catalogue "
            f"track {s4['nn_dist_old']:.3f} → {s4['nn_dist_new']:.3f}. A genre classifier trained on old data falls from "
            f"{s4['genre_acc_ref']:.3f} to {s4['genre_acc_shift']:.3f} accuracy on the shifted batch."),
          P("<b>If the PSI alert fires:</b> first check whether the input pipeline changed (units, missing values, a new feature extractor): that would be a bug, not drift. "
            "If the data is correct it is data drift (inputs moved); check if the mood clusters still describe the new tracks. "
            "Concept drift (the meaning of the mood or of a hit changes) needs labels or listening feedback, which this project does not have, so it can only be guessed from falling quality."),
          fig("stage4_psi", 11.5),
          P("<b>What CI checks and what it misses.</b> It checks style (ruff), the API contract, drift and fairness helper functions, and that the image builds. "
            "It does not check model quality on real FMA data (the data is not in the repository), fairness on real data, or the real load of the service.", body)]

# ------------------------------------------------------------------ 6 stage 5
ra = {r["known_features"]: r["success_mean"] for r in reid}
story += [P("6. Stage 5: case study and essay", h1),
          P("<b>Case study: the Netflix Prize and the re-identification of \"anonymous\" ratings.</b> In 2006 Netflix published about 100 million movie ratings from roughly "
            "480,000 customers for a public contest on recommendation quality. Names were removed and user ids replaced by numbers. In 2008 Narayanan and Shmatikov "
            "showed that a handful of approximate facts about a person, such as a few ratings and rough dates, could be matched against public IMDb profiles and "
            "single out the right record, because sparse, high-dimensional records are almost unique. A second contest was cancelled after privacy complaints and a lawsuit. "
            "The lesson is that removing names is not anonymization."),
          P(f"<b>Link to my results.</b> My catalogue is only 8 numbers per track, but the same effect appears. I simulated an attacker who knows <i>m</i> of the 8 "
            f"audio features of a track, each with small noise (5% of one standard deviation), and looks for the nearest catalogue track. With 2 known features the right track "
            f"is the first hit {100 * ra[2]:.0f}% of the time, with 3 features {100 * ra[3]:.0f}%, with 4 features {100 * ra[4]:.0f}%. "
            f"The same logic explains the nearest-neighbour privacy test of Stage 2: synthetic rows are only safe if they are not closer to training rows than to unseen rows "
            f"(ratio {pv['gan']['ratio_train_over_test']:.2f} for the GAN). Also, the recommender in this project would be dangerous with user histories: a few plays could identify a listener. "
            f"That is why the API takes audio features and never user ids."),
          P("<b>Essay: My project in 2030.</b> By 2030 I expect the mood map to be built on a foundation model for audio rather than on eight hand-made features. "
            "A model trained on millions of tracks gives embeddings that capture instruments, language of the lyrics and production style, and it needs very little "
            "labelled data. That would help small, local music, which my features describe badly. It would also hide problems: the embeddings come from a training set "
            "I did not choose, so the popularity bias I measured would be buried inside the model and harder to test. I would keep the same checks (null model, bootstrap stability, "
            "exposure ratios) and run them on the embeddings."),
          P("Regulation will make this work compulsory. The EU AI Act already asks for documentation, data governance and human oversight for some systems, and a music recommender "
            "is likely to fall under transparency and bias-reporting rules at least for large platforms. A Model Card like mine, with fairness intervals and a list of who can be harmed, "
            "will be a normal part of a release. The creator side matters as well: artists will ask how often they are recommended, and exposure ratios are a ready-made answer."),
          P("Edge AI changes the privacy story. If the mood model runs on the phone, listening history never leaves the device and the re-identification risk from the Netflix case shrinks. "
            "A small VAE or distilled embedding model is enough for this task. Finally, explainability: a cluster named \"energetic, danceable\" is easy to explain, but a hit score is not. "
            "By 2030 I would show listeners and artists a short reason next to each recommendation (which sound features matched) and let them switch popularity weighting off. "
            "The biggest open problem stays the same as today: listens are a measure of what was shown, not only of what people like, so any system trained on them repeats its own past.")]

story += [P("7. Limitations and statement on AI tools", h1),
          P("Region comes from rough coordinate boxes and is missing for most tracks; language is almost always missing; both are not missing at random. "
            "FMA is a free-music catalogue, not mainstream pop, so results may not carry over to commercial services. Listens are one website's counts. "
            "Echo Nest features come from one vendor and one era. The GAN and VAE are small and trained for a limited number of steps. The null model only covers two kinds of "
            "structure-less data. The drift batch is simulated, not real. Fairness here is about artist regions, not about listeners."),
          P("<b>AI tools:</b> I used an AI assistant (Claude) to help structure the code and draft the text of this report. I ran the notebook myself, "
            "checked the numbers, and can explain and reproduce every part. Numbers in this report are generated from <i>results/results.json</i>.")]

doc = SimpleDocTemplate("report.pdf", pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                        title="The Music Mood Map", author=AUTHOR)
doc.build(story)

# ------------------------------------------------------------------ model card pdf
with open("MODEL_CARD.md", encoding="utf-8") as f:
    card = f.read().splitlines()
cs = [P(escape(card[0].lstrip("# ")), ParagraphStyle("ct", parent=ss["Title"], fontSize=16))]
for line in card[1:]:
    if line.strip():
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(line))
        cs.append(P(t, ParagraphStyle("c", parent=body, fontSize=9.5, leading=12.8, spaceAfter=5)))
SimpleDocTemplate("model_card.pdf", pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                  bottomMargin=1.5 * cm, title="Model Card").build(cs)
print("report.pdf and model_card.pdf written")
