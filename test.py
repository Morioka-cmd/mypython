x = 100 + 200
# test.txtファイルを読み込む
with open("test.txt", "r") as file:
    x = file.readline()
    print(x)


# うるう年を判別する関数
def is_leap_year(year):
    if year % 4 == 0:
        if year % 100 == 0:
            if year % 400 == 0:
                return True
            else:
                return False
        else:
            return True
    else:
        return False
