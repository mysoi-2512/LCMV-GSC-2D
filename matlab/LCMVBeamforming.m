function LCMVBeamforming(M,N,theta,theta0,g,sv,nv)
% LCMV Beamforming using ULA
% M: number of antenna elements
% N: number of snapshots
% theta: vector of all DoAs [deg.]
% theta0: desired DoA [deg.]
% g: beamforming gain
% sv: vector of signal variance
% nv: white noise variance
%
% Example: LCMVBeamforming(8,200,[30 0 -30],30,1,[1 1 1],0.1);
% Updated 31 October 2024

tic
d=length(theta);

A=[];
a=[1];
a0=[1];
U=[];
Utotal=zeros(N,M);
Mx=zeros(N,1);
Rs=zeros(M);%signal correlation matrix
if nv==0 
    nv1=0.00001;
else
    nv1=nv;
end;
noise=sqrt(nv1).*randn(1,N);%noise
Rn=nv1*eye(M);%noise correlation matrix
delta=0.5;% inter-element spacing over wavelength

%Find steering vectors and correlation matices
for jj=1:d
    for i=1:(M-1)
    a=[a exp(-1 j*i*2*pi*delta*sin(theta(jj)*pi/180))];%steering vector
    end
u=sqrt(sv(jj)).*randn(1,N);% N snapshots for jjth signal received at the first element,...
%...first element is reference point
U=[U,transpose(u)];%matrix of beamformer inputs
Mx=Mx+transpose(u+noise);%mixed beamformer inputs plus noise
uu=transpose(u+noise)*a;% N snapshots for jjth signal received at all M elements,...
%...it is outter product giving a NxM matrix
Utotal=Utotal+uu;
a=transpose(a);    
Rs=Rs+[a*sv(jj)*ctranspose(a)];
a=[1];
end;

%Find total correlation matrix
R=Rs+Rn;%total correlation matrix

%Mxn=Mx+transpose(noise);%mixed beamformer inputs plus noise

%Find optimum weight vector
for i=1:(M-1)
    a0=[a0 exp(-1 j*i*2*pi*delta*sin(theta0*pi/180))];%steering vector for theta0
end;
a0=transpose(a0);
wopt=(g*pinv(R)*a0)/(ctranspose(a0)*pinv(R)*a0);

%Plot beam-pattern
aa=[1];
ag=[];%array gain
r=0.1; %Angle resolution, [deg.]

for k=1:180/r; 
th(k)=-90+k*r;  
for i=1:(M-1)
    aa=[aa exp(-1 j*i*2*pi*delta*sin(th(k)*pi/180))];%steering vector
end
aa=transpose(aa);
ag=[ag ctranspose(wopt)*aa];
aa=[1];
end;
figure;
plot([-(90-r):r:90],(abs(ag).^2),'b','LineWidth',1.5);
xlabel('Angle [degree]');ylabel('Beam pattern');title(['Beam pattern of LCMV Beamformer. Number of antennas: ',num2str(M),'. Signal variance: ', num2str(sv), '. Noise variance: ', num2str(nv)]);
grid;

%Plot beamformer output 
yy=[];
y=ctranspose(wopt)*transpose(Utotal);
yy=[yy,y];
k=find(theta==theta0);
e1=sqrt(sum((abs(Mx)-abs(U(:,k))).^2)/N);% RMSE between desired signal and input signal
e2=sqrt(sum((transpose(abs(yy))-abs(U(:,k))).^2)/N);% RMSE between desired signal and output signal

figure;
plot(abs(yy),'b','LineWidth',1.5);hold;
plot(abs(U(:,k)),'g--','LineWidth',2);
plot(abs(Mx),'r.-','LineWidth',1);hold
xlabel('Time samples');ylabel('Amplitude');title(['LCMV Beamformer output. Number of antennas: ',num2str(M),'. Signal variance: ', num2str(sv), '. Noise variance: ', num2str(nv)]);
legend('Beamformer output','Desired signal','Beamformer input');
grid;
toc