"""Create small, clearly synthetic CSV data for a zero-download demo."""
import csv
from pathlib import Path


def generate(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    genres=['Adventure','Comedy','Drama','Horror','Mystery','Animation','Romance','Sci-Fi']
    with (directory/'movies.csv').open('w',encoding='utf-8',newline='') as file:
        writer=csv.writer(file);writer.writerow(['movieId','title','genres'])
        for mid in range(1,49):
            a=genres[(mid-1)%8]; b=genres[(mid+2)%8]
            writer.writerow([mid,f'Synthetic Demo Film {mid:02}',f'{a}|{b}'])
    with (directory/'ratings.csv').open('w',encoding='utf-8',newline='') as file:
        writer=csv.writer(file);writer.writerow(['userId','movieId','rating','timestamp'])
        for uid in range(1,13):
            for idx in range(24):
                mid=(uid*7+idx*5)%48+1
                rating=.5+((uid*3+mid*7+idx)%10)*.5
                writer.writerow([uid,mid,rating,1_600_000_000+uid*100+idx])
    with (directory/'tags.csv').open('w',encoding='utf-8',newline='') as file:
        writer=csv.writer(file);writer.writerow(['userId','movieId','tag','timestamp'])
        for mid in range(1,49):writer.writerow([1,mid,f'synthetic theme {genres[mid%8]}',1_600_000_100])

if __name__=='__main__':generate(Path(__file__).resolve().parent/'demo_data')
