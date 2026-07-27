from ecg_nas.cli import train
import click


def invoke_train():
    result_simple = []
    result_baseline = []
    ctx_obj = click.Context(train)
    for i in range(0,10):
        simple_gsnr = ctx_obj.invoke(train,batch_size=8, model = "Simple1DCNN", model_params = '{"conv1_in": 2, "conv1_out": 32, "conv1_ks": 5, "conv1_padding": 2, "num_outputs": 2}')
        result_simple.append(simple_gsnr)
    for i in range(0,10):
        baseline_gsnr = ctx_obj.invoke(train,batch_size=8)
        result_baseline.append(baseline_gsnr)
    return result_baseline, result_simple
    

if __name__ == "__main__":
    result_baseline, result_simple= invoke_train()
    print("Baseline Results: ", result_baseline)
    print("Simple Results: ", result_simple)

    