import os
os.chdir (r'C:\Users\pedro\OneDrive\Desktop\SINAL EEG')
import mne
from mne.preprocessing import ICA
import matplotlib.pyplot as plt
import numpy as np
import glob
from mne.time_frequency.tfr import morlet

#1 passo importar dados do participante + filtragem
p_id = '1'
#frequencia de interesse (filto)
#corta tudo abaixo de 1 e tudo acima 30
low_cut = 1
high_cut = 30
#frequencia de ruido da energia eletrica
freqs = (60,120,180,240)

#carrega os dados e visualiza
part = mne.io.read_raw_brainvision (p_id + '.vhdr', preload = True)
part.compute_psd ().plot()
part.info ['ch_names']

#aplicação da filtragem
part2 = part.copy().filter (low_cut, high_cut)
part2.notch_filter (freqs=freqs)
part2.compute_psd ().plot()
part2.set_montage ("brainproducts-RNP-BA-128")


#Plotagem para verificar os canais ruins
part2.plot(block=True)
part2.info['bads']
part2.interpolate_bads (reset_bads=True)

#salva da filtragem anterior
part2.save (p_id + "filt.fif", overwrite = True)

#Dentro do ICA - arquivos para rodar o ICA (separa sinais que variam do orginal em sinais independentes)
part_ica = part2.copy()
events_ica, events_dict = mne.events_from_annotations (part_ica)  #fazer eventos para ICA
epochs_ica = mne.Epochs(part_ica, events_ica, #épocas (janela do erp) do ICA
                        tmin=-1.0, tmax=2.0 #segundo antes e depois respectivamente (3s),
                        baseline= None,
                        preload=True)#carrega o arquivo completo 
epochs_ica.plot (block = True) #remover segmentos ruins para ICA
print (epochs_ica) #visualização de quantas épocas sobraram depois da remoção 
epochs_ica.drop_bad ()  #remove épocas ruins tiradas visualmente
ica = ICA (n_components=0.99, max_iter="auto", random_state=42, method= 'fastica') #cria o algoritmo ICA
#compoents = sinais diferentes (qtd ou porcentagem)
ica.fit (epochs_ica) #analisa os ICs (não muda nada no arquivo)
ica.plot_components ()
    
#comparar os dados dos componentes com a análise automática feita com base em um Limiar 
#estabelecido para encontrar EOGs usando os canais 'Fp1', 'Fp2', 'F7', 'F8'
ica.exclude = []
num_excl = 0
max_ic = 2
z_thresh = 3.5
z_step = .05

while num_excl < max_ic:
    eog_indices, eog_scores = ica.find_bads_eog(epochs_ica,         #eog = eeg do olho a partir do qual assumimos os canais ch_name
                                                ch_name=['Fp1', 'Fp2', 'F7', 'F8'], 
                                                threshold=z_thresh
                                                )
    num_excl = len(eog_indices)
    z_thresh -= z_step # won't impact things if num_excl is ≥ n_max_eog 
ica.exclude = eog_indices
print('Final z threshold = ' + str(round(z_thresh, 2))) #diz qual foi o limiar encontrado para dizer que o componente deve ser removido
ica.plot_scores(eog_scores); #plota os componentes escolhidos

#estabelecendo parâmetros para criação das épocas ( vai ser aplicado no arquivo principal)
tmin = -1.0
tmax = 2.0
event_mapping = {"id curto": 10, "nm curto": 1001, "nm medio":1002, "mo medio":1004, "mo curto": 1008, "pseud medio": 1009, "pseud longo": 1011, "mo longo": 1012, "pseud curto": 1015}
events, events_dict = mne.events_from_annotations (part)
#nm = não morfologico medio
#criação das épocas (principal)
epochs = mne.Epochs (part2, events,
                     event_id=event_mapping,
                     tmin=tmin, tmax=tmax,
                     baseline=None,
                     preload = True,
                     )
print (epochs)


#plotagem do valor de amplitude de cada sensor ao longo do tempo (média das épocas)
epochs.average().plot()


#correção de artefato de piscada com ICA

epochs2 = ica.apply(epochs.copy()) # Aplicar correção

epochs2.info['bads'] = ['Fp1','Fp2']
epochs2.apply_baseline(baseline=(-0.2,0))

#interpolacao
epochs2.info['bads'] = []
epochs2.interpolate_bads(reset_bads=True)

#média
evoked = epochs2.average()
evoked.plot()

#seleção de regioes de intresse
roi_anterior_esq  = ['F3', 'FC1', 'FC5', 'FT9']
roi_anterior_dir  = ['F4', 'FC2', 'FC6', 'FT10']
roi_central       = ['Fz', 'Cz', 'C3', 'C4', 'FC1', 'FC2']
roi_posterior_esq = ['CP1', 'CP5', 'P3', 'P7', 'O1', 'Oz', 'Pz']
roi_posterior_dir = ['CP2', 'CP6', 'P4', 'P8', 'O2']

#cálculo da frquencia
freqs = np.arange (3, 30, 3)
n_cycles = freqs / 3.0
condicao = {
    "id curto": epochs2['id curto'],
    "mo curto": epochs2['mo curto'],
    "mo medio": epochs2['mo medio'],
    'mo longo': epochs2['mo longo'],
    'pseud curto': epochs2['pseud curto'],
    'pseud medio': epochs2['pseud medio'],
    'pseud longo': epochs2['pseud longo'],
    'nm curto': epochs2['nm curto'],
    'nm medio': epochs2['nm medio']
}
#cálculo de tempo e frequencia
tfrs = {}
itcs = {}

for cond, epo in condicao.items():
    tfr, itc = epo.compute_tfr (method='morlet',
                               freqs = freqs,
                               n_cycles= n_cycles,
                               return_itc=True, 
                               average=True)
    tfrs[cond] = tfr
    itcs[cond] = itc

fig, axes = plt.subplots(1, 3, figsize=(14, 4)) # variavel fig, recebe axes (eixos = trfs) = plot function (linha, colunas, figsize(tamanho da figura))

tfrs["mo curto"].plot(
    picks=roi_central, combine='mean',
    baseline=(-1.0, 0), mode='logratio',
    axes=axes[0], show=False
)

axes [0].set_title ("MO Curto")

tfrs["mo medio"].plot(
    picks=roi_central, combine='mean',
    baseline=(-1.0, 0), mode='logratio',
    axes=axes[1], show=False
)

axes [1].set_title ("MO Medio")

tfrs["mo longo"].plot(
    picks=roi_central, combine='mean',
    baseline=(-1.0, 0), mode='logratio',
    axes=axes[2], show=False
)
axes [2].set_title ("MO longo")
plt.tight_layout()
plt.show()
