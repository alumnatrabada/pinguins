import pandas as pd

numerical = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
especies = ['Adelie', 'Chinstrap', 'Gentoo']


def predict_single(pingui, dv, sc, model):
    # Preparem el pingüí nou igual que les dades d'entrenament:
    # primer escalem les variables numèriques i després fem el one-hot
    df = pd.DataFrame([pingui])
    df[numerical] = sc.transform(df[numerical])
    x = dv.transform(df.to_dict(orient='records'))

    # El model retorna 0, 1 o 2, i ho passem al nom de l'espècie
    y_pred = model.predict(x)
    return (y_pred[0], especies[y_pred[0]])