function [e1,e2,wopt]=GSCBeamforming(M,N,theta,theta0,g,sv,nv,view)
% GSC Beamforming using ULA
% M: number of antenna elements
% N: number of snapshots
% theta: vector of all DoAs [deg.] including desired DoA (theta0)and
%        interference DoAs, for constraint matrix
% theta0: vector of desired DoAs [deg.]
% g: vector of beamforming gains
% sv: vector of signal variances (including desired signals(in theta0)and interferers
% nv: white noise variance
% view: plot all figures. if view==1 then plotting, if view==0 no plotting
%
% e1: RMSE between desired signal and beamformer input signal
% e2: RMSE between desired signal and beamformer output signal
% wopt: vector of GSC beamforming weights
%
% Example: [e1,e2,wopt]=GSCBeamforming(20,200,[30 0 -10],[30 -10],[1 0 1],[1 1 1],0.1,1);
% (Updated 31 October 2024)
%
tic
d=length(theta);

C=[];% Constraint matrix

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
    a=[a exp(-1j*i*2*pi*delta*sin(theta(jj)*pi/180))];%steering vector    
    %a=[a (1+0.1*randn(1,1))*exp(-1j*i*2*pi*delta*sin(theta(jj)*pi/180))];%imperfect steering vector
    end;   
C=[C,transpose(a)];% define constraint matrix
u=sqrt(sv(jj)).*randn(1,N);% N snapshots for jjth signal received at the first element,...
%...first element is reference point
U=[U,transpose(u)];% matrix of beamformer inputs
Mx=Mx+transpose(u+noise);% mixed beamformer inputs plus noise
uu=transpose(u+noise)*a;% N snapshots for jjth signal received at all M elements,...
%...it is outter product giving a NxM matrix
Utotal=Utotal+uu;
a=transpose(a);    
Rs=Rs+[a*sv(jj)*ctranspose(a)];
a=[1];
end;

% Find total correlation matrix
R=Rs+Rn;% total correlation matrix

Ca=null(ctranspose(C)); % a basis for the orthogonal complement of the space spanned by the columns of matrix C 

% Find fixed weighting vector component which satisfies the constraints
wq=C*pinv(ctranspose(C)*C)*transpose(g);

% Find (optimum) adjustable weighting vector component which is unaffected by the constraints
wao=pinv(ctranspose(Ca)*R*Ca)*ctranspose(Ca)*R*wq;

%----------------------
% Find optimum weight vector
%for i=1:(M-1)
    %a0=[a0 exp(-1j*i*2*pi*delta*sin(theta0*pi/180))];%steering vector for theta0
%end;
%a0=transpose(a0);
%wopt=(g*pinv(R)*a0)/(ctranspose(a0)*pinv(R)*a0)
%-----------------------

% Overall weighting vector
wopt=wq-Ca*wao;

%Plot beam-pattern
aa=[1];
ag=[];%array gain
r=0.1; %Angle resolution, [deg.]

for k=1:180/r; 
th(k)=-90+k*r;  
for i=1:(M-1)
    aa=[aa exp(-1j*i*2*pi*delta*sin(th(k)*pi/180))];%steering vector
end
aa=transpose(aa);
ag=[ag ctranspose(wopt)*aa];
aa=[1];
end;

% Determine RMSE
yy=[];
y=ctranspose(wopt)*transpose(Utotal);
yy=[yy,y];
kk=find(theta==theta0(1));% Determine RMSE for the first desired DoA
e1=sqrt(sum((abs(Mx)-abs(U(:,kk))).^2)/N);% RMSE between desired signal and input signal
e2=sqrt(sum((transpose(abs(yy))-abs(U(:,kk))).^2)/N);% RMSE between desired signal and output signal

if view==1
figure;
plot([-(90-r):r:90],(abs(ag).^2),'b','LineWidth',1.5);
xlabel('Angle [degree]');ylabel('Beam pattern');title(['Beam pattern of GSC Beamformer. Number of antennas: ',num2str(M),'. Signal variance: ', num2str(sv), '. Noise variance: ', num2str(nv)]);
grid;

figure;
polar([-(90-r):r:90]*(pi/180),(abs(ag).^2),'b');
xlabel('Angle [degree]');ylabel('Beam pattern');title(['Beam pattern of GSC Beamformer. Number of antennas: ',num2str(M),'. Signal variance: ', num2str(sv), '. Noise variance: ', num2str(nv)]);
grid;

%Plot beamformer output 
figure;
plot(abs(yy),'b:','LineWidth',1.5);hold;
plot(abs(U(:,kk)),'g--','LineWidth',2);
plot(abs(Mx),'r.-','LineWidth',1);hold
xlabel('Time samples');ylabel('Amplitude');title(['GSC Beamformer output. Number of antennas: ',num2str(M),'. Signal variance: ', num2str(sv), '. Noise variance: ', num2str(nv)]);
legend('Beamformer output','Desired signal','Beamformer input');
grid;
end;
toc