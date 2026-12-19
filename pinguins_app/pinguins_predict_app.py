import pickle
from flask import Flask, jsonify, request
from pinguins_predict_service import predict_single

app = Flask('pinguins-predict')

# Carreguem els quatre models, cadascun amb el seu DictVectorizer i el seu escalador
with open('models/lr-model.pck', 'rb') as f:
    dv, sc, lr = pickle.load(f)

with open('models/svm-model.pck', 'rb') as f:
    dv, sc, svm = pickle.load(f)

with open('models/tree-model.pck', 'rb') as f:
    dv, sc, tree_model = pickle.load(f)

with open('models/knn-model.pck', 'rb') as f:
    dv, sc, knn = pickle.load(f)


# Llegeix les dades del pingüí, fa la predicció amb el model indicat
# i retorna el resultat en JSON
def resposta(model):
    pingui = request.get_json()
    classe, especie = predict_single(pingui, dv, sc, model)

    result = {
        'classe': int(classe),
        'especie': especie,
    }
    return jsonify(result)


# Cada model té la seva ruta
@app.route('/predict/lr', methods=['POST'])
def predict_lr():
    return resposta(lr)


@app.route('/predict/svm', methods=['POST'])
def predict_svm():
    return resposta(svm)


@app.route('/predict/tree', methods=['POST'])
def predict_tree():
    return resposta(tree_model)


@app.route('/predict/knn', methods=['POST'])
def predict_knn():
    return resposta(knn)


if __name__ == '__main__':
    app.run(debug=True, port=8000)