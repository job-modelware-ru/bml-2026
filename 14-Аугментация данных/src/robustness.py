"""Устойчивость классификатора к смещениям тестовых изображений."""
from experiment import (SHIFTS, SEEDS, RESULTS, augment_data, save_csv,
                        load_digits, train_test_split, LogisticRegression,
                        accuracy_score, f1_score, np, plt, shift)


def transform(X, dy, dx):
    return np.stack([shift(img, (dy, dx), order=1, mode='constant', cval=0) for img in X])


def run():
    X, y = load_digits(return_X_y=True)
    X = X.reshape(-1, 8, 8) / 16
    rows = []
    for seed in SEEDS:
        pool, test, yp, yt = train_test_split(X, y, test_size=.2, stratify=y, random_state=seed)
        train, _, labels, _ = train_test_split(pool, yp, train_size=200, stratify=yp, random_state=seed)
        variants = {'baseline': (train, labels), 'repeat': (np.tile(train,(5,1,1)), np.tile(labels,5)),
                    'mild': augment_data(train, labels,.5), 'augmentation': augment_data(train, labels,1)}
        tests = {'clean': (test, yt)}
        for strength in [.5, 1, 1.5]:
            tests[f'axis_{strength}'] = (np.concatenate([transform(test, strength*dy, strength*dx) for dy,dx in SHIFTS]), np.tile(yt,4))
        tests['diagonal_1'] = (np.concatenate([transform(test, dy, dx) for dy in [-1,1] for dx in [-1,1]]), np.tile(yt,4))
        for method,(images,targets) in variants.items():
            # Компенсируем увеличение числа объектов, сохраняя эффективную L2-регуляризацию.
            model = LogisticRegression(C=200/len(targets), max_iter=2000, random_state=42)
            model.fit(images.reshape(-1,64),targets)
            for condition,(images_test, targets_test) in tests.items():
                pred = model.predict(images_test.reshape(-1,64))
                rows.append(dict(seed=seed, method=method, condition=condition, n_test=len(targets_test), accuracy=accuracy_score(targets_test,pred), macro_f1=f1_score(targets_test,pred,average='macro')))
    return rows


def summarize(rows):
    out=[]
    for method in dict.fromkeys(r['method'] for r in rows):
        for condition in dict.fromkeys(r['condition'] for r in rows):
            s=[r for r in rows if r['method']==method and r['condition']==condition]
            a=np.array([r['accuracy'] for r in s]); f=np.array([r['macro_f1'] for r in s])
            out.append(dict(method=method,condition=condition,accuracy_mean=a.mean(),accuracy_std=a.std(ddof=1),macro_f1_mean=f.mean(),macro_f1_std=f.std(ddof=1)))
    return out


def plot(summary):
    fig,ax=plt.subplots(figsize=(8,5))
    for method,label in [('baseline','Original'),('repeat','Repeated x5'),('mild','Shift 0.5 px'),('augmentation','Shift 1 px')]:
        s=[r for r in summary if r['method']==method and r['condition']!='diagonal_1']
        ax.errorbar([0,.5,1,1.5],[100*r['accuracy_mean'] for r in s],yerr=[100*r['accuracy_std'] for r in s],marker='o',capsize=3,label=label)
    ax.set(xlabel='Test shift (pixels)',ylabel='Accuracy (%)',title='Robustness to test-time shifts (mean ± SD, 5 splits)',xticks=[0,.5,1,1.5]);ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(RESULTS/'robustness_curve.png',dpi=180);plt.close(fig)

if __name__=='__main__':
    RESULTS.mkdir(exist_ok=True)
    rows=run(); summary=summarize(rows)
    save_csv(RESULTS/'robustness_metrics.csv',rows);save_csv(RESULTS/'robustness_summary.csv',summary);plot(summary)
    for r in summary: print(r['method'],r['condition'],round(100*r['accuracy_mean'],2))
