import pymysql
from pymysql import cursors
from configuration import config
from web.schemas import AddressAlignmentResponse
from runner.predict import NERPredictor


def address_alignment(user_message):
    """地址对齐函数"""
    # 初始化预测器和映射器
    detail_list = (
        'assist', 'cellno', 'community', 'devzone', 'floorno', 'houseno', 'B-poi', 'road', 'roadno', 'subpoi',
        'intersection', 'distance', 'village_group')
    predictor = NERPredictor()
    mapper = AddressMapper()

    try:
        # 进行预测
        tokens, labels = predictor.predict(user_message)
        # print(tokens, labels)
        label_dict = {'省份': None, '城市': None, '区县': None, '街道': None, '详细地址': None}
        start = 0
        for i in range(len(tokens)):
            if labels[i] == 'B-prov':
                start = i
            elif labels[i] == 'E-prov':
                label_dict['省份'] = ''.join(tokens[start:i + 1])
            elif labels[i] == 'B-city':
                start = i
            elif labels[i] == 'E-city':
                city = ''.join(tokens[start:i + 1])
                if city in ['北京市', '上海市', '天津市', '重庆市']:
                    label_dict['省份'] = city
                    label_dict['城市'] = city
                else:
                    label_dict['城市'] = city
            elif labels[i] == 'B-district':
                start = i
            elif labels[i] == 'E-district':
                label_dict['区县'] = ''.join(tokens[start:i + 1])
            elif labels[i] == 'B-town':
                start = i
            elif labels[i] == 'E-town':
                label_dict['街道'] = ''.join(tokens[start:i + 1])
            elif labels[i].endswith(detail_list):
                label_dict['详细地址'] = ''.join(tokens[i:])
                break
        # print(f'识别结果：{label_dict}')
        address = mapper.map_to_response(label_dict)
        return address
    except Exception as e:
        print(f"地址对齐过程中出错: {e}")
        return {
            '省份': None,
            '城市': None,
            '区县': None,
            '街道': None,
            '详细地址': user_message  # 出错时返回原始消息作为详细地址
        }


class AddressMapper:
    def map_to_response(self, label_dict):
        """将预测结果映射到响应对象"""
        region_type_map = {
            '街道': 5,
            '区县': 4,
            '城市': 3,
            '省份': 2
        }

        area_list = [0, 0, '省份', '城市', '区县', '街道']
        flag = [True] * 6
        region_name = ''

        with pymysql.connect(**config.MYSQL_CONFIG) as conn:
            with conn.cursor(cursors.DictCursor) as cursor:
                # 从低级别到高级别遍历
                for key, region_type in sorted(region_type_map.items(), key=lambda x: x[1], reverse=True):
                    if not label_dict[key]:
                        flag[region_type] = False
                        continue

                    region_name = label_dict[key]

                    # 尝试使用当前级别信息查询
                    sql = 'SELECT full_name FROM region WHERE region_type=%s AND full_name LIKE %s'
                    cursor.execute(sql, (region_type, f'%{region_name}%'))
                    results = cursor.fetchall()

                    if not results:
                        flag[region_type] = False
                        continue

                    # 如果有多个匹配结果，尝试使用更高级别信息过滤
                    if len(results) > 1:
                        # 构建更高级别的过滤条件
                        higher_filters = []
                        higher_params = []

                        for higher_key, higher_type in region_type_map.items():
                            if higher_type < region_type and label_dict[higher_key]:
                                higher_filters.append(f"full_name LIKE %s")
                                higher_params.append(f'%{label_dict[higher_key]}%')

                        # 如果有更高级别的过滤条件，应用它们
                        if higher_filters:
                            sql_with_filters = sql + ' AND ' + ' AND '.join(higher_filters)
                            cursor.execute(sql_with_filters, [region_type, f'%{region_name}%'] + higher_params)
                            filtered_results = cursor.fetchall()

                            if filtered_results:
                                results = filtered_results

                    # 使用第一个匹配结果
                    if results:
                        full_name_list = results[0]['full_name'].split()
                        n = len(full_name_list) - 1

                        # 从当前级别向上填充行政单位信息
                        for i in range(region_type, 1, -1):
                            if n >= 0:
                                label_dict[area_list[i]] = full_name_list[n]
                                n -= 1
                            else:
                                flag[i] = False

                        # 跳出循环，因为已经找到匹配
                        break
                    else:
                        flag[region_type] = False

        # 将未找到的行政单位置为None
        for i in range(5, 1, -1):
            if not flag[i]:
                label_dict[area_list[i]] = None

        return label_dict


def predict_one(user_message):
    label_dict = address_alignment(user_message)
    mapper = AddressMapper()
    address = mapper.map_to_response(label_dict)
    response = AddressAlignmentResponse(
        province=address['省份'],
        city=address['城市'],
        district=address['区县'],
        town=address['街道'],
        detail=address['详细地址']
    )
    return response


def predict_batch_test(user_message_list):
    mapper = AddressMapper()
    for user_message in user_message_list:
        label_dict = address_alignment(user_message)
        address = mapper.map_to_response(label_dict)
        print(address)


if __name__ == '__main__':
    # user_message = '中国浙江省杭州市余杭区葛墩路27号楼'
    # print(predict_one(user_message))
    text = [
        "中国浙江省杭州市余杭区葛墩路27号楼",
        "北京市通州区永乐店镇27号楼",
        "北京市市辖区高地街道27号楼",
        "新疆维吾尔自治区划阿拉尔市金杨镇27号楼",
        "甘肃省南市文县碧口镇27号楼",
        "陕西省渭南市华阴市罗镇27号楼",
        "西藏自治区拉萨市墨竹工卡县工卡镇27号楼",
        "广州市花都区花东镇27号楼",
    ]
    predict_batch_test(text)
