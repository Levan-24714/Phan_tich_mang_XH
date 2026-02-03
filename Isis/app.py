from flask import Flask, request


app = Flask(__name__)

#route
@app.route('/') #định nghĩa là 1 API cho ngườu dùng truy cập


# tao funtion moi
def home():
    return"Hello flask for ml"

#rest API

#get method

@app.route("/ping", methods=["GET"])

def ping():
    return {"status":"ok"} #json

#post method
@app.route("/echo", methods=["POST"])

def echo():
    data = request.get_json()
    return {"You sent": data} #json

if __name__ == "__main__":
    app.run(debug=True)    #chay ung dung voi che do giai thich loi sai, debug = true cho phep chay tung buoc